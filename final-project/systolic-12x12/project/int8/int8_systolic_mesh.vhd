library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

-- Output-stationary signed INT8 matrix tile. Operands move one cell per
-- clock; each cell retains its own 32-bit dot product until writeback.
entity int8_systolic_mesh is
    generic (
        N : positive := 12;
        ROW_BITS : positive := 4
    );
    port (
        clk : in std_logic;
        clear : in std_logic;
        west : in std_logic_vector(8*N-1 downto 0);
        north : in std_logic_vector(8*N-1 downto 0);
        result_row_index : in std_logic_vector(ROW_BITS-1 downto 0);
        result_row : out std_logic_vector(32*N-1 downto 0)
    );
end entity;

architecture rtl of int8_systolic_mesh is
    subtype operand is signed(7 downto 0);
    subtype accumulator is signed(31 downto 0);
    type operand_grid is array (natural range <>, natural range <>) of operand;
    type operand_delay is array (natural range <>) of operand;
    type column_results is array (natural range <>) of accumulator;
    signal eastbound : operand_grid(0 to N-1, 0 to N);
    signal southbound : operand_grid(0 to N, 0 to N-1);
begin
    eastbound(0, 0) <= signed(west(7 downto 0));
    southbound(0, 0) <= signed(north(7 downto 0));

    -- Delay row r and column c by r and c clocks. This makes the kth
    -- activation and weight meet at cell (r,c) on the same clock.
    skew_edges : for lane in 1 to N-1 generate
        signal activation_delay, weight_delay : operand_delay(1 to lane);
    begin
        shift_operands : process(clk)
        begin
            if rising_edge(clk) then
                if clear = '1' then
                    activation_delay <= (others => (others => '0'));
                    weight_delay <= (others => (others => '0'));
                else
                    activation_delay(1) <= signed(west(8*lane+7 downto 8*lane));
                    weight_delay(1) <= signed(north(8*lane+7 downto 8*lane));
                    for stage in 2 to lane loop
                        activation_delay(stage) <= activation_delay(stage-1);
                        weight_delay(stage) <= weight_delay(stage-1);
                    end loop;
                end if;
            end if;
        end process;
        eastbound(lane, 0) <= activation_delay(lane);
        southbound(0, lane) <= weight_delay(lane);
    end generate;

    columns : for col in 0 to N-1 generate
        signal sums : column_results(0 to N-1);
    begin
        result_row(32*col+31 downto 32*col) <=
            std_logic_vector(sums(to_integer(unsigned(result_row_index))))
                when unsigned(result_row_index) < N else (others => '0');

        processing_elements : for row in 0 to N-1 generate
            signal product : signed(15 downto 0);
            signal sum : accumulator;
            attribute use_dsp : string;
            attribute use_dsp of sum : signal is "yes";
        begin
            forward_and_accumulate : process(clk)
            begin
                if rising_edge(clk) then
                    if clear = '1' then
                        eastbound(row, col+1) <= (others => '0');
                        southbound(row+1, col) <= (others => '0');
                        product <= (others => '0');
                        sum <= (others => '0');
                    else
                        eastbound(row, col+1) <= eastbound(row, col);
                        southbound(row+1, col) <= southbound(row, col);
                        product <= eastbound(row, col) * southbound(row, col);
                        sum <= sum + resize(product, sum'length);
                    end if;
                end if;
            end process;
            sums(row) <= sum;
        end generate;
    end generate;
end architecture;
