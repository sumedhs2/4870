`timescale 1ns/1ps

module systolic_case #(parameter N = 12)(output reg passed = 0);
    localparam H = 6, W = 7, CIN = 3, COUT = 16, KH = 2, KW = 3;
    localparam OH = H-KH+1, OW = W-KW+1, TAPS = KH*KW*CIN;
    reg clk = 0, rst = 1, valid = 0, we = 0;
    reg [18:0] addr = 0;
    reg [31:0] wdata = 0;
    wire [31:0] rdata;
    wire done, error;

    int8_conv_mmio #(.ARRAY_SIZE(N)) dut (
        .clk(clk), .rst(rst), .bus_valid(valid), .bus_we(we),
        .bus_addr(addr), .bus_wdata(wdata), .bus_rdata(rdata),
        .bus_ready(), .busy(), .done(done), .error(error)
    );
    always #10 clk = ~clk;

    task automatic write_reg(input [18:0] address, input [31:0] value);
        @(negedge clk);
        addr = address; wdata = value; we = 1; valid = 1;
        @(negedge clk);
        valid = 0; we = 0;
    endtask

    task automatic read_reg(input [18:0] address, output reg [31:0] value);
        @(negedge clk);
        addr = address; valid = 1;
        @(negedge clk);
        valid = 0; value = rdata;
    endtask

    function automatic integer activation(input integer i);
        activation = ((29*i+13) % 256) - 128;
    endfunction

    function automatic integer weight(input integer t, c);
        weight = ((37*t+23*c+7) % 256) - 128;
    endfunction

    function automatic integer reference_conv(input integer p, c);
        integer ky, kx, ic, src, t;
        begin
            reference_conv = c*39 - 400;
            for (ky = 0; ky < KH; ky++)
                for (kx = 0; kx < KW; kx++)
                    for (ic = 0; ic < CIN; ic++) begin
                        src = (((p/OW+ky)*W) + p%OW+kx)*CIN+ic;
                        t = (ky*KW+kx)*CIN+ic;
                        reference_conv += activation(src)*weight(t,c);
                    end
        end
    endfunction

    integer i, t, c, p, phase, expected, timeout;
    reg [31:0] actual;
    initial begin
        repeat (4) @(negedge clk);
        rst = 0;
        read_reg(19'h00048, actual);
        if (actual !== N) $fatal(1, "Array size got %0d, expected %0d", actual, N);
        write_reg(19'h00008, H);
        write_reg(19'h0000c, W);
        write_reg(19'h00010, CIN);
        write_reg(19'h00014, COUT);
        write_reg(19'h00018, KH);
        write_reg(19'h0001c, KW);
        for (i = 0; i < H*W*CIN; i++) write_reg(19'h10000 + i*4, activation(i));
        for (t = 0; t < TAPS; t++)
            for (c = 0; c < COUT; c++) write_reg(19'h20000+t*64+c*4, weight(t,c));
        for (c = 0; c < COUT; c++) write_reg(19'h30000+c*4, c*39-400);

        for (phase = 0; phase < 2; phase++) begin
            write_reg(19'h00000, phase == 0 ? 1 : 11);
            timeout = 0;
            while (!done && !error && timeout < 2000) begin
                @(negedge clk);
                timeout++;
            end
            if (!done || error) $fatal(1, "%0dx%0d convolution failed", N, N);
            for (p = 0; p < OH*OW; p++)
                for (c = 0; c < COUT; c++) begin
                    expected = reference_conv(p,c);
                    if (phase == 1) expected = expected < 0 ? 0 : 2*expected;
                    read_reg(19'h40000+p*64+c*4, actual);
                    if ($signed(actual) !== expected)
                        $fatal(1, "N=%0d pass=%0d pixel=%0d channel=%0d got=%0d expected=%0d",
                               N, phase, p, c, $signed(actual), expected);
                end
        end
        $display("Systolic %0dx%0d passed", N, N);
        passed = 1;
    end
endmodule

module tb_int8_systolic;
    wire pass10, pass12;
    systolic_case #(.N(10)) test10(pass10);
    systolic_case #(.N(12)) test12(pass12);
    initial begin
        wait (pass10 && pass12);
        $display("INT8_SYSTOLIC_PASS");
        $finish;
    end
    initial begin
        #500000;
        $fatal(1, "Systolic test timed out");
    end
endmodule
