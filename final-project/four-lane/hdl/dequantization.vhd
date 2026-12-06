----------------------------------------------------------------------------------
-- Dequantization Unit
--
-- Gregory Ling, 2024
----------------------------------------------------------------------------------

library work;
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity dequantization is
    generic(
        C_DATA_WIDTH : integer := 32;
        C_TID_WIDTH : integer := 1;
        C_OUT_WIDTH : integer := 8
    );
    port(
        S_AXIS_TREADY : out std_logic;
        S_AXIS_TDATA  : in  std_logic_vector(C_DATA_WIDTH-1 downto 0);
        S_AXIS_TLAST  : in  std_logic;
        S_AXIS_TID    : in  std_logic_vector(C_TID_WIDTH-1 downto 0);
        S_AXIS_TVALID : in  std_logic;

        relu : in std_logic;
        q_scale : in std_logic_vector(C_DATA_WIDTH-1 downto 0);
        q_zero : in std_logic_vector(C_OUT_WIDTH-1 downto 0);

        M_AXIS_TREADY : in  std_logic;
        M_AXIS_TDATA  : out std_logic_vector(C_OUT_WIDTH-1 downto 0);
        M_AXIS_TLAST  : out std_logic;
        M_AXIS_TID    : out std_logic_vector(C_TID_WIDTH-1 downto 0);
        M_AXIS_TVALID : out std_logic;

        clk : in std_logic;
        rst : in std_logic
    );
end dequantization;

architecture Behavioral of dequantization is
    -- q_scale is unsigned Q0.32 for a 32-bit accumulator.
    signal product : signed(2*C_DATA_WIDTH downto 0);
    signal product_valid, product_last : std_logic;
    signal product_id : std_logic_vector(C_TID_WIDTH-1 downto 0);
    signal result_valid, advance : std_logic;
    constant MAX_OUTPUT : integer := 2**(C_OUT_WIDTH-1)-1;
    constant MIN_OUTPUT : integer := -2**(C_OUT_WIDTH-1);
begin
    advance <= not result_valid or M_AXIS_TREADY;
    S_AXIS_TREADY <= advance and not rst;
    M_AXIS_TVALID <= result_valid;

    requantize : process(clk)
        variable scaled : signed(C_DATA_WIDTH+1 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                product_valid <= '0';
                result_valid <= '0';
            elsif advance = '1' then
                product_valid <= S_AXIS_TVALID;
                if S_AXIS_TVALID = '1' then
                    product <= signed(S_AXIS_TDATA) * signed('0' & q_scale);
                    product_last <= S_AXIS_TLAST;
                    product_id <= S_AXIS_TID;
                end if;
                result_valid <= product_valid;
                if product_valid = '1' then
                    scaled := resize(product(product'high downto C_DATA_WIDTH), scaled'length);
                    if relu = '1' and scaled < 0 then
                        scaled := (others => '0');
                    end if;
                    scaled := scaled + resize(signed(q_zero), scaled'length);
                    if scaled > MAX_OUTPUT then
                        M_AXIS_TDATA <= std_logic_vector(to_signed(MAX_OUTPUT, C_OUT_WIDTH));
                    elsif scaled < MIN_OUTPUT then
                        M_AXIS_TDATA <= std_logic_vector(to_signed(MIN_OUTPUT, C_OUT_WIDTH));
                    else
                        M_AXIS_TDATA <= std_logic_vector(resize(scaled, C_OUT_WIDTH));
                    end if;
                    M_AXIS_TLAST <= product_last;
                    M_AXIS_TID <= product_id;
                end if;
            end if;
        end if;
    end process;
end Behavioral;
