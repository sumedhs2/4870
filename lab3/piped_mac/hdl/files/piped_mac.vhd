-------------------------------------------------------------------------
-- piped_mac.vhd
-- 3-stage pipelined AXI-Stream MAC. One new input accepted every cycle.
--
--   Stage 1 (S1): input registers   a, b + sideband (valid/last/user/id)
--   Stage 2 (S2): multiplier output prod = a*b (+ sideband)
--   Stage 3 (S3): accumulate        acc <= acc + prod, drives output regs
--
-- Critical path is now max(multiply, 32-bit add) instead of multiply+add.
-- Latency: 3 cycles from accepted input to valid output.
--
-- Back-pressure: if the output register holds a result the master has not
-- taken (TVALID=1, TREADY=0) the WHOLE pipeline freezes (adv = '0') and
-- SD_AXIS_TREADY drops, so nothing is ever lost or overwritten.
--
-- 'first' lives in S3 (the accumulator stage) so the restart lines up with
-- the correct element. It is set by reset and after a beat with TLAST.
-- TUSER = '1' also forces a restart on that element.
-------------------------------------------------------------------------

library work;
library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;

entity piped_mac is
  generic(
      C_DATA_WIDTH : integer := 8
    );
    port (
        ACLK    : in std_logic;
        ARESETN : in std_logic;

        -- AXIS slave data interface
        SD_AXIS_TREADY : out std_logic;
        SD_AXIS_TDATA  : in  std_logic_vector(C_DATA_WIDTH*2-1 downto 0);
        SD_AXIS_TLAST  : in  std_logic;
        SD_AXIS_TUSER  : in  std_logic;
        SD_AXIS_TVALID : in  std_logic;
        SD_AXIS_TID    : in  std_logic_vector(7 downto 0);

        -- AXIS master accumulate result out interface
        MO_AXIS_TVALID : out std_logic;
        MO_AXIS_TDATA  : out std_logic_vector(31 downto 0);
        MO_AXIS_TLAST  : out std_logic;
        MO_AXIS_TREADY : in  std_logic;
        MO_AXIS_TID    : out std_logic_vector(7 downto 0)
    );

attribute SIGIS : string;
attribute SIGIS of ACLK : signal is "Clk";

end piped_mac;

architecture behavioral of piped_mac is
    constant ACC_WIDTH : integer := 32;

    -- pipeline advance enable (global stall)
    signal adv : std_logic;

    -- stage 1
    signal s1_valid : std_logic := '0';
    signal s1_a     : signed(C_DATA_WIDTH-1 downto 0) := (others => '0');
    signal s1_b     : signed(C_DATA_WIDTH-1 downto 0) := (others => '0');
    signal s1_last  : std_logic := '0';
    signal s1_user  : std_logic := '0';
    signal s1_id    : std_logic_vector(7 downto 0) := (others => '0');

    -- stage 2
    signal s2_valid : std_logic := '0';
    signal s2_prod  : signed(ACC_WIDTH-1 downto 0) := (others => '0');
    signal s2_last  : std_logic := '0';
    signal s2_user  : std_logic := '0';
    signal s2_id    : std_logic_vector(7 downto 0) := (others => '0');

    -- stage 3 (accumulator + output registers)
    signal acc_reg       : signed(ACC_WIDTH-1 downto 0) := (others => '0');
    signal first         : std_logic := '1';
    signal out_data_reg  : std_logic_vector(ACC_WIDTH-1 downto 0) := (others => '0');
    signal out_valid_reg : std_logic := '0';
    signal out_last_reg  : std_logic := '0';
    signal out_id_reg    : std_logic_vector(7 downto 0) := (others => '0');

begin

    assert C_DATA_WIDTH*2 <= ACC_WIDTH
        report "piped_mac: product (2*C_DATA_WIDTH bits) does not fit the 32-bit accumulator"
        severity failure;

    adv <= '0' when (out_valid_reg = '1' and MO_AXIS_TREADY = '0') else '1';

    SD_AXIS_TREADY <= adv;
    MO_AXIS_TVALID <= out_valid_reg;
    MO_AXIS_TDATA  <= out_data_reg;
    MO_AXIS_TLAST  <= out_last_reg;
    MO_AXIS_TID    <= out_id_reg;

    process (ACLK)
        variable acc_next : signed(ACC_WIDTH-1 downto 0);
    begin
        if rising_edge(ACLK) then
            if ARESETN = '0' then
                s1_valid      <= '0';
                s2_valid      <= '0';
                acc_reg       <= (others => '0');
                first         <= '1';
                out_data_reg  <= (others => '0');
                out_valid_reg <= '0';
                out_last_reg  <= '0';
                out_id_reg    <= (others => '0');
            elsif adv = '1' then
                -- Stage 1: capture inputs (only a real transfer is marked valid)
                s1_valid <= SD_AXIS_TVALID;
                s1_a     <= signed(SD_AXIS_TDATA(C_DATA_WIDTH-1 downto 0));
                s1_b     <= signed(SD_AXIS_TDATA(C_DATA_WIDTH*2-1 downto C_DATA_WIDTH));
                s1_last  <= SD_AXIS_TLAST;
                s1_user  <= SD_AXIS_TUSER;
                s1_id    <= SD_AXIS_TID;

                -- Stage 2: multiply
                s2_valid <= s1_valid;
                s2_prod  <= resize(s1_a * s1_b, ACC_WIDTH);
                s2_last  <= s1_last;
                s2_user  <= s1_user;
                s2_id    <= s1_id;

                -- Stage 3: accumulate and register the output
                if s2_valid = '1' then
                    if s2_user = '1' or first = '1' then
                        acc_next := s2_prod;
                    else
                        acc_next := acc_reg + s2_prod;
                    end if;
                    acc_reg       <= acc_next;
                    out_data_reg  <= std_logic_vector(acc_next);
                    out_valid_reg <= '1';
                    out_last_reg  <= s2_last;
                    out_id_reg    <= s2_id;
                    first         <= s2_last;
                else
                    out_valid_reg <= '0';
                    out_last_reg  <= '0';
                end if;
            end if;
        end if;
    end process;

end architecture behavioral;
