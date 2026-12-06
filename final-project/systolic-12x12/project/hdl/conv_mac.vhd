----------------------------------------------------------------------------------
-- Convolutional MAC Unit
--
-- Gregory Ling, 2024
----------------------------------------------------------------------------------

library work;
library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;

entity conv_mac is
  generic(
      C_DATA_WIDTH : integer := 32;
      C_OUTPUT_DATA_WIDTH : integer := 32
    );
    port (  
        S_AXIS_TREADY : out std_logic;
        S_AXIS_TDATA  : in  std_logic_vector(C_DATA_WIDTH*2-1 downto 0);
        S_AXIS_TLAST  : in  std_logic;
        S_AXIS_TVALID : in  std_logic;

        lane_enable : in std_logic := '1';
        bias : in std_logic_vector(C_OUTPUT_DATA_WIDTH-1 downto 0);

        M_AXIS_TREADY : in  std_logic;
        M_AXIS_TDATA  : out std_logic_vector(C_OUTPUT_DATA_WIDTH-1 downto 0);
        M_AXIS_TLAST  : out std_logic;
        M_AXIS_TVALID : out std_logic;

        rst : in std_logic;
        clk : in std_logic
    );

end conv_mac;


architecture Behavioral of conv_mac is
    signal product : signed(2*C_DATA_WIDTH-1 downto 0);
    signal product_valid, product_last : std_logic;
    signal accumulator, result_data : signed(C_OUTPUT_DATA_WIDTH-1 downto 0);
    signal first_tap, result_valid, advance : std_logic;
begin
    -- Hold the pipeline when its output is waiting for the combiner.
    advance <= not result_valid or M_AXIS_TREADY;
    S_AXIS_TREADY <= advance and not rst;
    M_AXIS_TDATA <= std_logic_vector(result_data);
    M_AXIS_TVALID <= result_valid;
    M_AXIS_TLAST <= result_valid;

    multiply_accumulate : process(clk)
        variable total : signed(C_OUTPUT_DATA_WIDTH-1 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                product_valid <= '0';
                result_valid <= '0';
                first_tap <= '1';
            elsif advance = '1' then
                product_valid <= S_AXIS_TVALID and lane_enable;
                if S_AXIS_TVALID = '1' and lane_enable = '1' then
                    product <= signed(S_AXIS_TDATA(2*C_DATA_WIDTH-1 downto C_DATA_WIDTH))
                             * signed(S_AXIS_TDATA(C_DATA_WIDTH-1 downto 0));
                    product_last <= S_AXIS_TLAST;
                end if;

                result_valid <= '0';
                if product_valid = '1' then
                    if first_tap = '1' then
                        total := signed(bias) + resize(product, total'length);
                    else
                        total := accumulator + resize(product, total'length);
                    end if;
                    accumulator <= total;
                    first_tap <= product_last;
                    if product_last = '1' then
                        result_data <= total;
                        result_valid <= '1';
                    end if;
                end if;
            end if;
        end if;
    end process;
end Behavioral;
