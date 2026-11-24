

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity piped_mac_tb is
end entity;

architecture sim of piped_mac_tb is
    constant C_DATA_WIDTH : integer := 8;
    constant CLK_PERIOD   : time := 10 ns;

    signal ACLK          : std_logic := '0';
    signal ARESETN       : std_logic := '0';
    signal SD_AXIS_TREADY: std_logic;
    signal SD_AXIS_TDATA : std_logic_vector(C_DATA_WIDTH*2-1 downto 0) := (others => '0');
    signal SD_AXIS_TLAST : std_logic := '0';
    signal SD_AXIS_TUSER : std_logic := '0';
    signal SD_AXIS_TVALID: std_logic := '0';
    signal SD_AXIS_TID   : std_logic_vector(7 downto 0) := (others => '0');
    signal MO_AXIS_TVALID: std_logic;
    signal MO_AXIS_TDATA : std_logic_vector(31 downto 0);
    signal MO_AXIS_TLAST : std_logic;
    signal MO_AXIS_TREADY: std_logic := '1';
    signal MO_AXIS_TID   : std_logic_vector(7 downto 0);

    procedure wait_clks(constant count : in natural) is
    begin
        for i in 1 to count loop
            wait until rising_edge(ACLK);
        end loop;
    end procedure;

begin
    uut : entity work.piped_mac
        generic map (C_DATA_WIDTH => C_DATA_WIDTH)
        port map (
            ACLK          => ACLK,
            ARESETN       => ARESETN,
            SD_AXIS_TREADY => SD_AXIS_TREADY,
            SD_AXIS_TDATA  => SD_AXIS_TDATA,
            SD_AXIS_TLAST  => SD_AXIS_TLAST,
            SD_AXIS_TUSER  => SD_AXIS_TUSER,
            SD_AXIS_TVALID => SD_AXIS_TVALID,
            SD_AXIS_TID    => SD_AXIS_TID,
            MO_AXIS_TVALID => MO_AXIS_TVALID,
            MO_AXIS_TDATA  => MO_AXIS_TDATA,
            MO_AXIS_TLAST  => MO_AXIS_TLAST,
            MO_AXIS_TREADY => MO_AXIS_TREADY,
            MO_AXIS_TID    => MO_AXIS_TID
        );

    clk_proc : process
    begin
        for i in 0 to 100000 loop
            ACLK <= '0';
            wait for CLK_PERIOD / 2;
            ACLK <= '1';
            wait for CLK_PERIOD / 2;
        end loop;
        wait;
    end process;

    stim_proc : process
    begin
        report "stim_proc started" severity note;
        -- Start with reset asserted and verify idle output conditions.
        SD_AXIS_TDATA  <= (others => '0');
        SD_AXIS_TLAST  <= '0';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TVALID <= '0';
        SD_AXIS_TID    <= (others => '0');
        MO_AXIS_TREADY <= '1';
        ARESETN        <= '0';

        wait_clks(3);
        assert MO_AXIS_TVALID = '0'
            report "Output valid should be low during reset" severity error;
        assert SD_AXIS_TREADY = '1'
            report "TREADY should be high while output is idle" severity error;

        ARESETN <= '1';
        wait_clks(2);

        --------------------------------------------------------------------------
        -- Basic positive arithmetic and accumulation.
        --------------------------------------------------------------------------
        SD_AXIS_TDATA  <= x"0101";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TID    <= x"01";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        SD_AXIS_TLAST  <= '0';
        SD_AXIS_TUSER  <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000001"
            report "Case 1 failed: expected 1" severity error;
        assert MO_AXIS_TLAST = '1'
            report "Case 1 failed: TLAST mismatch" severity error;
        assert MO_AXIS_TID = x"01"
            report "Case 1 failed: ID mismatch" severity error;
        wait until rising_edge(ACLK);

        SD_AXIS_TDATA  <= x"0203";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TID    <= x"02";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        SD_AXIS_TLAST  <= '0';
        SD_AXIS_TUSER  <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000007"
            report "Case 2 failed: expected 7" severity error;
        assert MO_AXIS_TLAST = '1'
            report "Case 2 failed: TLAST mismatch" severity error;
        assert MO_AXIS_TID = x"02"
            report "Case 2 failed: ID mismatch" severity error;
        wait until rising_edge(ACLK);

        --------------------------------------------------------------------------
        -- TUSER should initialize the accumulator with the current product.
        --------------------------------------------------------------------------
        SD_AXIS_TDATA  <= x"0103";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '1';
        SD_AXIS_TID    <= x"03";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        SD_AXIS_TLAST  <= '0';
        SD_AXIS_TUSER  <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000003"
            report "Case 3 failed: expected 3" severity error;
        assert MO_AXIS_TLAST = '1'
            report "Case 3 failed: TLAST mismatch" severity error;
        assert MO_AXIS_TID = x"03"
            report "Case 3 failed: ID mismatch" severity error;
        wait until rising_edge(ACLK);

        SD_AXIS_TDATA  <= x"0105";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TID    <= x"04";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        SD_AXIS_TLAST  <= '0';
        SD_AXIS_TUSER  <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000008"
            report "Case 4 failed: expected 8" severity error;
        assert MO_AXIS_TLAST = '1'
            report "Case 4 failed: TLAST mismatch" severity error;
        assert MO_AXIS_TID = x"04"
            report "Case 4 failed: ID mismatch" severity error;
        wait until rising_edge(ACLK);

        --------------------------------------------------------------------------
        -- Signed negative arithmetic should behave as two's complement.
        --------------------------------------------------------------------------
        SD_AXIS_TDATA  <= x"02FF";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TID    <= x"05";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        SD_AXIS_TLAST  <= '0';
        SD_AXIS_TUSER  <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000006"
            report "Case 5 failed: expected 6 after -2 accumulation" severity error;
        assert MO_AXIS_TLAST = '1'
            report "Case 5 failed: TLAST mismatch" severity error;
        assert MO_AXIS_TID = x"05"
            report "Case 5 failed: ID mismatch" severity error;
        wait until rising_edge(ACLK);

        --------------------------------------------------------------------------
        -- Zero multiplication and non-reset accumulation still work.
        --------------------------------------------------------------------------
        SD_AXIS_TDATA  <= x"0000";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TID    <= x"06";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        SD_AXIS_TLAST  <= '0';
        SD_AXIS_TUSER  <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000006"
            report "Case 6 failed: expected 6" severity error;
        assert MO_AXIS_TLAST = '1'
            report "Case 6 failed: TLAST mismatch" severity error;
        assert MO_AXIS_TID = x"06"
            report "Case 6 failed: ID mismatch" severity error;
        wait until rising_edge(ACLK);

        --------------------------------------------------------------------------
        -- Backpressure: while MO_AXIS_TREADY is low, the output is held and input
        -- should not be admitted until the master is ready again.
        --------------------------------------------------------------------------
        MO_AXIS_TREADY <= '0';
        SD_AXIS_TDATA  <= x"0102";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TID    <= x"07";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        SD_AXIS_TLAST  <= '0';
        SD_AXIS_TUSER  <= '0';
        wait_clks(1);
        assert SD_AXIS_TREADY = '0'
            report "TREADY should be low when output data is waiting and master is not ready" severity error;

        MO_AXIS_TREADY <= '1';
        wait_clks(1);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000008"
            report "Case 7 failed: expected 8 after backpressure" severity error;
        assert MO_AXIS_TLAST = '1'
            report "Case 7 failed: TLAST mismatch" severity error;
        assert MO_AXIS_TID = x"07"
            report "Case 7 failed: ID mismatch" severity error;
        wait until rising_edge(ACLK);

        --------------------------------------------------------------------------
        -- Verify completion with a final TUSER reset to check the accumulator is
        -- reloaded from a fresh product rather than continuing with stale state.
        --------------------------------------------------------------------------
        SD_AXIS_TDATA  <= x"0402";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '1';
        SD_AXIS_TID    <= x"08";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        SD_AXIS_TLAST  <= '0';
        SD_AXIS_TUSER  <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000008"
            report "Case 8 failed: expected 8 after TUSER reset" severity error;
        assert MO_AXIS_TLAST = '1'
            report "Case 8 failed: TLAST mismatch" severity error;
        assert MO_AXIS_TID = x"08"
            report "Case 8 failed: ID mismatch" severity error;
        wait until rising_edge(ACLK);

        SD_AXIS_TDATA  <= x"0101";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TID    <= x"09";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        SD_AXIS_TLAST  <= '0';
        SD_AXIS_TUSER  <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000009"
            report "Case 9 failed: expected 9" severity error;
        assert MO_AXIS_TLAST = '1'
            report "Case 9 failed: TLAST mismatch" severity error;
        assert MO_AXIS_TID = x"09"
            report "Case 9 failed: ID mismatch" severity error;

        report "All piped_mac_tb checks completed successfully." severity note;
        wait;
    end process;

end architecture;
