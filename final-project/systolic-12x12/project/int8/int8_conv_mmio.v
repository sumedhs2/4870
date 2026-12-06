`timescale 1ns/1ps


module int8_conv_mmio #(
    parameter integer MAX_INPUT  = 4096,
    parameter integer MAX_TAPS   = 144,
    parameter integer MAX_PIXELS = 1024,
    parameter integer ARRAY_SIZE  = 12
)(
    input  wire        clk,
    input  wire        rst,

    // memory mapped bus
    input  wire        bus_valid,
    input  wire        bus_we,
    input  wire [18:0] bus_addr,
    input  wire [31:0] bus_wdata,
    output reg  [31:0] bus_rdata,
    output wire        bus_ready,

    // status
    output wire        busy,
    output reg         done,
    output reg         error
);

    // state machine
    localparam IDLE         = 4'd0,
               PREP         = 4'd1,
               ISSUE        = 4'd2,
               DRAIN        = 4'd3,
               STORE        = 4'd4,
               ACC_READ     = 4'd5,
               POOL_READ    = 4'd6,
               POOL_CAPTURE = 4'd7,
               POOL_WRITE   = 4'd8,
               CLEAR_TILE   = 4'd9;

    reg [3:0] state;

    // config registers
    reg [7:0] cfg_h, cfg_w, cfg_cin, cfg_cout, cfg_kh, cfg_kw;
    reg       cfg_relu, cfg_accumulate;

    reg [15:0] out_w, out_h, num_pixels, num_taps;

    // pooling state
    reg [15:0] pool_index, pool_x, pool_y, pool_row_base, pool_pixels;
    reg [1:0]  pool_phase;// which pixel of the 2x2 window
    reg signed [31:0] pool_max [0:15];// running max per channel

    // output address of the current pool window pixel
    wire [15:0] pool_source = pool_row_base
                            + (pool_phase[1] ? out_w : 16'd0)
                            + (pool_x << 1)
                            + pool_phase[0];

    localparam integer LANE_BITS = $clog2(ARRAY_SIZE);
    reg [15:0] pix, tile_pixel, tap, tap_offset, tap_in_row, drain_cycle;
    reg [15:0] input_stride, kernel_row_bytes;
    reg [15:0] cursor_pixel, cursor_x, cursor_base, cursor_row_base;
    reg [LANE_BITS-1:0] setup_row, store_row;
    reg [15:0] row_base [0:ARRAY_SIZE-1];
    reg [ARRAY_SIZE-1:0] row_active;
    reg high_group, operands_valid;
    wire issue = state == ISSUE;
    wire clear_tile = rst || state == CLEAR_TILE;

    wire [8*ARRAY_SIZE-1:0] west, north;
    wire [32*ARRAY_SIZE-1:0] result_row;
    int8_systolic_mesh #(.N(ARRAY_SIZE), .ROW_BITS(LANE_BITS)) mesh (
        .clk(clk), .clear(clear_tile), .west(west), .north(north),
        .result_row_index(store_row), .result_row(result_row)
    );

    // bus address decode
    wire [15:0] bank_idx    = bus_addr[15:2];
    wire [3:0]  bank        = bank_idx[3:0];// low bits pick the bank
    wire [15:0] bank_offset = bank_idx >> 4;// rest is the offset in bank

    wire rd_req = bus_valid && !bus_we;
    wire wr_req = bus_valid &&  bus_we;

    wire [2:0] region = bus_addr[18:16];

    wire input_rd  = rd_req && region == 3'd1;
    wire wt_rd     = rd_req && region == 3'd2;
    wire result_rd = rd_req && region == 3'd4;

    // datapath storage
    reg [31:0] ctrl_read;
    reg [2:0]  rd_region;// region latched from the last read
    reg [3:0]  rd_bank;// bank latched from the last read

    reg signed [31:0] biases [0:15];
    reg signed [7:0]  weight_data [0:15];
    reg signed [31:0] output_data [0:15];


    // per channel weight and output memories
    genvar g;
    generate
        for (g = 0; g < 16; g = g + 1) begin: BANKS

            (* ram_style = "block" *) reg signed [7:0] weights [0:MAX_TAPS-1];
            (* ram_style = "block" *) reg [31:0]       outputs [0:MAX_PIXELS-1];

            // weight write and read addressing
            wire mem_wr = wr_req && state == IDLE && bank == g;
            wire [15:0] weight_addr = issue ? tap : bank_offset;

            // A second pass covers logical channels ARRAY_SIZE through 15.
            wire write_output = g < cfg_cout &&
                (state == POOL_WRITE || (state == STORE && high_group == (g >= ARRAY_SIZE)));
            wire [15:0] out_write_addr = (state == POOL_WRITE) ? pool_index : pix;
            wire [15:0] out_read_addr  = (state == ACC_READ)  ? pix :
                                         (state == POOL_READ) ? pool_source : bank_offset;
            wire out_read_en = (state == ACC_READ || state == POOL_READ || result_rd);

            // add the old output when accumulating then apply relu
            wire signed [31:0] dot_product = result_row[32*(g % ARRAY_SIZE) +: 32];
            wire signed [31:0] accumulated = dot_product + biases[g]
                                          + (cfg_accumulate ? output_data[g] : 32'sd0);
            wire signed [31:0] raw_write   = (state == POOL_WRITE) ? pool_max[g] : accumulated;
            wire [31:0] out_write_data     = (cfg_relu && raw_write < 0) ? 32'd0 : raw_write;

            always @(posedge clk) begin
                if (mem_wr && region == 3'd2 && bank_offset < MAX_TAPS)
                    weights[bank_offset] <= bus_wdata[7:0];

                if (issue || wt_rd)
                    weight_data[g] <= weights[weight_addr];

                if (write_output)
                    outputs[out_write_addr] <= out_write_data;

                if (out_read_en)
                    output_data[g] <= outputs[out_read_addr];
            end
        end
    endgenerate

    // Broadcast each input write to the read replicas. Each mesh row then
    // reads its own output pixel's receptive field at one tap per cycle.
    wire signed [7:0] in_data [0:ARRAY_SIZE-1];
    generate
        for (g = 0; g < ARRAY_SIZE; g = g + 1) begin: LANES
            (* ram_style = "block" *) reg signed [7:0] input_mem [0:MAX_INPUT-1];
            reg signed [7:0] read_data;
            wire [15:0] input_addr = issue ? row_base[g] + tap_offset : bank_idx;
            always @(posedge clk) begin
                if (wr_req && region == 3'd1 && state == IDLE && bank_idx < MAX_INPUT)
                    input_mem[bank_idx] <= bus_wdata[7:0];
                if ((issue && row_active[g]) || (g == 0 && input_rd && !busy))
                    read_data <= input_mem[input_addr];
            end
            assign in_data[g] = read_data;
            assign west[8*g +: 8] = operands_valid && row_active[g] ? read_data : 8'd0;

            wire [7:0] upper_weight;
            if (g + ARRAY_SIZE < 16) begin: UPPER
                assign upper_weight = weight_data[g + ARRAY_SIZE];
            end else begin: NO_UPPER
                assign upper_weight = 8'd0;
            end
            assign north[8*g +: 8] = !operands_valid ? 8'd0 :
                high_group ? (g + ARRAY_SIZE < cfg_cout ? upper_weight : 8'd0) :
                             (g < cfg_cout ? weight_data[g] : 8'd0);
        end
    endgenerate

    always @(posedge clk)
        operands_valid <= !rst && issue;

    assign busy      = (state != IDLE);
    assign bus_ready = bus_valid;

    integer k;

    // read data mux
    always @* begin
        case (rd_region)
            3'd1:    bus_rdata = {{24{in_data[0][7]}}, in_data[0]};
            3'd2:    bus_rdata = {{24{weight_data[rd_bank][7]}}, weight_data[rd_bank]};
            3'd4:    bus_rdata = output_data[rd_bank];
            default: bus_rdata = ctrl_read;
        endcase
    end

    // main control logic
    always @(posedge clk) begin
        if (rst) begin
            // reset everything
            state <= IDLE;
            done  <= 0;
            error <= 0;

            cfg_h <= 0; cfg_w <= 0; cfg_cin <= 0; cfg_cout <= 0; cfg_kh <= 0; cfg_kw <= 0;
            cfg_relu <= 0; cfg_accumulate <= 0;

            pool_index <= 0; pool_x <= 0; pool_y <= 0; pool_row_base <= 0;
            pool_pixels <= 0; pool_phase <= 0;

            pix <= 0; tile_pixel <= 0; tap <= 0; tap_offset <= 0; tap_in_row <= 0;
            drain_cycle <= 0; input_stride <= 0; kernel_row_bytes <= 0;
            cursor_pixel <= 0; cursor_x <= 0; cursor_base <= 0; cursor_row_base <= 0;
            setup_row <= 0; store_row <= 0; row_active <= 0; high_group <= 0;
            out_w <= 0; out_h <= 0; num_pixels <= 0; num_taps <= 0;

            ctrl_read <= 0; rd_region <= 0; rd_bank <= 0;

            for (k = 0; k < 16; k = k + 1) begin
                biases[k]   <= 0;
                pool_max[k] <= 32'sh80000000;
            end
        end else begin

            // bus reads
            if (rd_req) begin
                rd_region <= region;
                rd_bank   <= bank;

                case (region)
                    3'd0: case (bus_addr[7:2])
                        0:  ctrl_read <= {30'd0, cfg_relu, 1'b0};// control
                        1:  ctrl_read <= {29'd0, error, done, busy};// status
                        2:  ctrl_read <= cfg_h;
                        3:  ctrl_read <= cfg_w;
                        4:  ctrl_read <= cfg_cin;
                        5:  ctrl_read <= cfg_cout;
                        6:  ctrl_read <= cfg_kh;
                        7:  ctrl_read <= cfg_kw;
                        16: ctrl_read <= 32'h4d414332;// id word
                        17: ctrl_read <= 32'h504f4f4c;// pool id word
                        18: ctrl_read <= ARRAY_SIZE;
                        default: ctrl_read <= 0;
                    endcase
                    3'd1: ctrl_read <= 0; // input RAM read port value available via in_data next cycle
                    3'd2: ctrl_read <= 0;
                    3'd3: ctrl_read <= biases[bank];
                    3'd4: ctrl_read <= 0;
                    default: ctrl_read <= 0;
                endcase
            end

            // bus writes
            if (wr_req) begin
                case (region)
                    3'd0: case (bus_addr[7:2])

                        // control register
                        0: begin
                            if (state == IDLE) cfg_relu <= bus_wdata[1];

                            if (bus_wdata[2]) begin
                                // start pooling
                                done <= 0; error <= 0;

                                // pooling needs a finished conv with even dims
                                if (state != IDLE || out_w == 0 || out_h == 0 || out_w[0] || out_h[0])
                                    error <= 1;
                                else begin
                                    pool_index <= 0; pool_x <= 0; pool_y <= 0;
                                    pool_row_base <= 0; pool_phase <= 0;
                                    pool_pixels <= (out_w >> 1) * (out_h >> 1);
                                    for (k = 0; k < 16; k = k + 1) pool_max[k] <= 32'sh80000000;
                                    state <= POOL_READ;
                                end

                            end else if (bus_wdata[0]) begin
                                // start convolution
                                done <= 0; error <= 0;

                                // reject bad configs
                                if (state != IDLE || cfg_h == 0 || cfg_w == 0 || cfg_cin == 0 || cfg_cout == 0 || cfg_cout > 16 ||
                                    cfg_kh == 0 || cfg_kw == 0 || cfg_kh > cfg_h || cfg_kw > cfg_w ||
                                    cfg_h * cfg_w * cfg_cin > MAX_INPUT || cfg_kh * cfg_kw * cfg_cin > MAX_TAPS ||
                                    (cfg_h - cfg_kh + 1) * (cfg_w - cfg_kw + 1) > MAX_PIXELS)
                                    error <= 1;
                                else begin
                                    cfg_accumulate <= bus_wdata[3];
                                    tile_pixel <= 0;
                                    cursor_pixel <= 0; cursor_x <= 0;
                                    cursor_base <= 0; cursor_row_base <= 0;
                                    setup_row <= 0; high_group <= 0;
                                    input_stride <= cfg_w * cfg_cin;
                                    kernel_row_bytes <= cfg_kw * cfg_cin;
                                    out_w <= cfg_w - cfg_kw + 1;
                                    out_h <= cfg_h - cfg_kh + 1;
                                    num_pixels <= (cfg_h - cfg_kh + 1) * (cfg_w - cfg_kw + 1);
                                    num_taps   <= cfg_kh * cfg_kw * cfg_cin;
                                    state <= PREP;
                                end
                            end
                        end

                        // shape registers only writable while idle
                        2: if (state == IDLE) cfg_h    <= bus_wdata[7:0];
                        3: if (state == IDLE) cfg_w    <= bus_wdata[7:0];
                        4: if (state == IDLE) cfg_cin  <= bus_wdata[7:0];
                        5: if (state == IDLE) cfg_cout <= bus_wdata[7:0];
                        6: if (state == IDLE) cfg_kh   <= bus_wdata[7:0];
                        7: if (state == IDLE) cfg_kw   <= bus_wdata[7:0];
                        default: ;
                    endcase

                    3'd3: if (state == IDLE) biases[bank] <= bus_wdata;
                    default: ;
                endcase
            end

            // engine state machine
            case (state)
                IDLE: ;

                // Gather base addresses for consecutive output pixels, including
                // tiles that cross an output row boundary.
                PREP: begin
                    row_base[setup_row] <= cursor_base;
                    row_active[setup_row] <= cursor_pixel < num_pixels;
                    cursor_pixel <= cursor_pixel + 16'd1;
                    if (cursor_x == out_w - 1) begin
                        cursor_x <= 0;
                        cursor_row_base <= cursor_row_base + input_stride;
                        cursor_base <= cursor_row_base + input_stride;
                    end else begin
                        cursor_x <= cursor_x + 16'd1;
                        cursor_base <= cursor_base + cfg_cin;
                    end
                    if (setup_row == ARRAY_SIZE - 1) begin
                        setup_row <= 0;
                        state <= CLEAR_TILE;
                    end else setup_row <= setup_row + 1'b1;
                end

                CLEAR_TILE: begin
                    tap <= 0; tap_offset <= 0; tap_in_row <= 0;
                    drain_cycle <= 0;
                    pix <= tile_pixel;
                    store_row <= 0;
                    state <= ISSUE;
                end

                ISSUE: begin
                    if (tap == num_taps - 1) state <= DRAIN;
                    else begin
                        tap <= tap + 16'd1;
                        if (tap_in_row == kernel_row_bytes - 1) begin
                            tap_in_row <= 0;
                            tap_offset <= tap_offset + input_stride - kernel_row_bytes + 16'd1;
                        end else begin
                            tap_in_row <= tap_in_row + 16'd1;
                            tap_offset <= tap_offset + 16'd1;
                        end
                    end
                end

                // The synchronous read adds one cycle. The farthest PE then
                // receives the last pair after two traversals of N-1 links.
                // Each PE has one additional registered multiply stage.
                DRAIN: begin
                    if (drain_cycle == 2 * (ARRAY_SIZE - 1) + 1)
                        state <= cfg_accumulate ? ACC_READ : STORE;
                    else drain_cycle <= drain_cycle + 16'd1;
                end

                ACC_READ: state <= STORE;

                STORE: begin
                    if (store_row == ARRAY_SIZE - 1 || pix == num_pixels - 1) begin
                        if (!high_group && cfg_cout > ARRAY_SIZE) begin
                            high_group <= 1;
                            state <= CLEAR_TILE;
                        end else if (pix == num_pixels - 1) begin
                            state <= IDLE;
                            done <= 1;
                        end else begin
                            high_group <= 0;
                            tile_pixel <= pix + 16'd1;
                            state <= PREP;
                        end
                    end else begin
                        pix <= pix + 16'd1;
                        store_row <= store_row + 1'b1;
                        state <= cfg_accumulate ? ACC_READ : STORE;
                    end
                end


                // max pool 2x2
                POOL_READ: state <= POOL_CAPTURE;

                POOL_CAPTURE: begin
                    for (k = 0; k < 16; k = k + 1)
                        if (k < cfg_cout && $signed(output_data[k]) > pool_max[k]) pool_max[k] <= output_data[k];

                    if (pool_phase == 2'd3) state <= POOL_WRITE;
                    else begin
                        pool_phase <= pool_phase + 2'd1;
                        state <= POOL_READ;
                    end
                end

                POOL_WRITE: begin
                    if (pool_index == pool_pixels - 1) begin
                        state <= IDLE;
                        done  <= 1;
                    end else begin
                        pool_index <= pool_index + 16'd1;

                        // step to the next window and wrap at row end
                        if (pool_x == (out_w >> 1) - 1) begin
                            pool_x <= 0;
                            pool_y <= pool_y + 16'd1;
                            pool_row_base <= pool_row_base + (out_w << 1);
                        end else pool_x <= pool_x + 16'd1;

                        pool_phase <= 0;
                        for (k = 0; k < 16; k = k + 1) pool_max[k] <= 32'sh80000000;
                        state <= POOL_READ;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
