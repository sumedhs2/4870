----------------------------------------------------------------------------------
-- Input & Filter Index Generator
--
-- Gregory Ling, 2024
----------------------------------------------------------------------------------

library work;
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity index_gen is
    generic(
        DIM_WIDTH : integer := 32;
        INPUT_ADDR_WIDTH : integer := 32;
        FILTER_ADDR_WIDTH : integer := 32;
        OUTPUT_ADDR_WIDTH : integer := 32
    );
    port(
        filter_w : in std_logic_vector(DIM_WIDTH-1 downto 0); -- Filter dimension width (Filter width)
        filter_h : in std_logic_vector(DIM_WIDTH-1 downto 0); -- Filter dimension height (Filter height)
        filter_c : in std_logic_vector(DIM_WIDTH-1 downto 0); -- Filter dimension channels (Filter channels == Input channels)
        output_w : in std_logic_vector(DIM_WIDTH-1 downto 0); -- Output dimension width (Output width)
        output_h : in std_logic_vector(DIM_WIDTH-1 downto 0); -- Output dimension height (Output height)
        input_end_diff_fw : in std_logic_vector(INPUT_ADDR_WIDTH-1 downto 0); -- Amount to add to addr when completing a filter row
        input_end_diff_fh : in std_logic_vector(INPUT_ADDR_WIDTH-1 downto 0); -- Amount to add to addr when completing a filter column
        input_end_diff_fc : in std_logic_vector(INPUT_ADDR_WIDTH-1 downto 0); -- Amount to add to addr when completing a filter channel
        input_end_diff_ow : in std_logic_vector(INPUT_ADDR_WIDTH-1 downto 0); -- Amount to add to addr when completing an output row
        
        M_AXIS_TREADY : in std_logic;
        M_AXIS_TDATA_input_addr : out std_logic_vector(INPUT_ADDR_WIDTH-1 downto 0);
        M_AXIS_TDATA_filter_addr : out std_logic_vector(FILTER_ADDR_WIDTH-1 downto 0);
        M_AXIS_TLAST : out std_logic;
        M_AXIS_TVALID : out std_logic;

        conv_idle : in std_logic; -- When the convolution is idle, reset the index generator. Starts counting on falling edge
        rst : in std_logic;
        clk : in std_logic
    );
end index_gen;

architecture Behavioral of index_gen is
    signal filter_x, filter_y, channel : unsigned(DIM_WIDTH-1 downto 0);
    signal output_x, output_y : unsigned(DIM_WIDTH-1 downto 0);
    signal input_address : unsigned(INPUT_ADDR_WIDTH-1 downto 0);
    signal filter_address : unsigned(FILTER_ADDR_WIDTH-1 downto 0);
    signal last_x, last_y, last_channel, last_output_x, last_output_y : boolean;
    signal finished : std_logic;
begin
    last_x <= filter_x = unsigned(filter_w) - 1;
    last_y <= filter_y = unsigned(filter_h) - 1;
    last_channel <= channel = unsigned(filter_c) - 1;
    last_output_x <= output_x = unsigned(output_w) - 1;
    last_output_y <= output_y = unsigned(output_h) - 1;

    M_AXIS_TVALID <= not (rst or conv_idle or finished);
    M_AXIS_TLAST <= '1' when last_x and last_y and last_channel else '0';
    M_AXIS_TDATA_input_addr <= std_logic_vector(input_address);
    M_AXIS_TDATA_filter_addr <= std_logic_vector(filter_address);

    -- The software supplies the address corrections for each loop wrap.
    -- Negative corrections are represented modulo the input address width.
    advance_tap : process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' or conv_idle = '1' then
                filter_x <= (others => '0');
                filter_y <= (others => '0');
                channel <= (others => '0');
                output_x <= (others => '0');
                output_y <= (others => '0');
                input_address <= (others => '0');
                filter_address <= (others => '0');
                finished <= '0';
            elsif M_AXIS_TREADY = '1' and finished = '0' then
                filter_address <= filter_address + 1;
                if not last_x then
                    filter_x <= filter_x + 1;
                    input_address <= input_address + 1;
                else
                    filter_x <= (others => '0');
                    if not last_y then
                        filter_y <= filter_y + 1;
                        input_address <= input_address + unsigned(input_end_diff_fw);
                    else
                        filter_y <= (others => '0');
                        if not last_channel then
                            channel <= channel + 1;
                            input_address <= input_address + unsigned(input_end_diff_fh);
                        else
                            channel <= (others => '0');
                            filter_address <= (others => '0');
                            if not last_output_x then
                                output_x <= output_x + 1;
                                input_address <= input_address + unsigned(input_end_diff_fc);
                            elsif not last_output_y then
                                output_x <= (others => '0');
                                output_y <= output_y + 1;
                                input_address <= input_address + unsigned(input_end_diff_ow);
                            else
                                finished <= '1';
                            end if;
                        end if;
                    end if;
                end if;
            end if;
        end if;
    end process;
end Behavioral;
