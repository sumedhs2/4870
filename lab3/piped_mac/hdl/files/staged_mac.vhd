-------------------------------------------------------------------------
-- staged_mac.vhd
-- State-machine AXI-Stream MAC (one MAC every 2 cycles).
--
-- Changes from the first draft:
--   * 'first' flag: the accumulator restarts on reset and after any accepted
--     beat with TLAST, so back-to-back packets work even if TUSER is not
--     driven (the AXI FIFO / subset converter in Section 4 has no TUSER).
--     TUSER = '1' still forces a restart in the middle of a stream.
--   * assert that the product fits in the 32-bit accumulator path.
-------------------------------------------------------------------------

library work;
library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;

entity staged_mac is
  generic(
      C_DATA_WIDTH : integer := 8
    );
    port (
        ACLK        : in  std_logic;
        ARESETN     : in  std_logic;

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

end staged_mac;

architecture behavioral of staged_mac is
    constant ACC_WIDTH : integer := 32;

    type STATE_TYPE is (IDLE, OUTPUTTING);
    signal state : STATE_TYPE := IDLE;

    signal acc_reg       : signed(ACC_WIDTH-1 downto 0) := (others => '0');
    signal out_data_reg  : std_logic_vector(ACC_WIDTH-1 downto 0) := (others => '0');
    signal out_valid_reg : std_logic := '0';
    signal out_last_reg  : std_logic := '0';
    signal out_id_reg    : std_logic_vector(7 downto 0) := (others => '0');
    signal first         : std_logic := '1';  -- next accepted beat starts a new accumulation

begin

    assert C_DATA_WIDTH*2 <= ACC_WIDTH
        report "staged_mac: product (2*C_DATA_WIDTH bits) does not fit the 32-bit accumulator"
        severity failure;

    SD_AXIS_TREADY <= '1' when (state = IDLE) else '0';
    MO_AXIS_TVALID <= out_valid_reg;
    MO_AXIS_TDATA  <= out_data_reg;
    MO_AXIS_TLAST  <= out_last_reg;
    MO_AXIS_TID    <= out_id_reg;

    process (ACLK)
        variable a_val    : signed(C_DATA_WIDTH-1 downto 0);
        variable b_val    : signed(C_DATA_WIDTH-1 downto 0);
        variable prod_val : signed(ACC_WIDTH-1 downto 0);
        variable acc_next : signed(ACC_WIDTH-1 downto 0);
    begin
        if rising_edge(ACLK) then
            if ARESETN = '0' then
                state         <= IDLE;
                acc_reg       <= (others => '0');
                out_data_reg  <= (others => '0');
                out_valid_reg <= '0';
                out_last_reg  <= '0';
                out_id_reg    <= (others => '0');
                first         <= '1';
            else
                case state is
                    when IDLE =>
                        if SD_AXIS_TVALID = '1' then
                            a_val := signed(SD_AXIS_TDATA(C_DATA_WIDTH-1 downto 0));
                            b_val := signed(SD_AXIS_TDATA(C_DATA_WIDTH*2-1 downto C_DATA_WIDTH));
                            prod_val := resize(a_val * b_val, ACC_WIDTH);

                            if SD_AXIS_TUSER = '1' or first = '1' then
                                acc_next := prod_val;
                            else
                                acc_next := acc_reg + prod_val;
                            end if;

                            acc_reg       <= acc_next;
                            out_data_reg  <= std_logic_vector(acc_next);
                            out_valid_reg <= '1';
                            out_last_reg  <= SD_AXIS_TLAST;
                            out_id_reg    <= SD_AXIS_TID;
                            first         <= SD_AXIS_TLAST;  -- stream over -> next beat restarts
                            state         <= OUTPUTTING;
                        end if;

                    when OUTPUTTING =>
                        if MO_AXIS_TREADY = '1' then
                            out_valid_reg <= '0';
                            out_last_reg  <= '0';
                            state         <= IDLE;
                        end if;

                    when others =>
                        state <= IDLE;
                end case;
            end if;
        end if;
    end process;

end architecture behavioral;
