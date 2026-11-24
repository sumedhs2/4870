library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity staged_mac_tb is
end entity;

architecture sim of staged_mac_tb is
    constant C_DATA_WIDTH : integer := 8;
    constant CLK_PERIOD   : time := 10 ns;

    signal ACLK           : std_logic := '0';
    signal ARESETN        : std_logic := '0';
    signal SD_AXIS_TREADY : std_logic;
    signal SD_AXIS_TDATA  : std_logic_vector(C_DATA_WIDTH*2-1 downto 0) := (others => '0');
    signal SD_AXIS_TLAST  : std_logic := '0';
    signal SD_AXIS_TUSER  : std_logic := '0';
    signal SD_AXIS_TVALID : std_logic := '0';
    signal SD_AXIS_TID    : std_logic_vector(7 downto 0) := (others => '0');
    signal MO_AXIS_TVALID : std_logic;
    signal MO_AXIS_TDATA  : std_logic_vector(31 downto 0);
    signal MO_AXIS_TLAST  : std_logic;
    signal MO_AXIS_TREADY : std_logic := '1';
    signal MO_AXIS_TID    : std_logic_vector(7 downto 0);

    procedure wait_clks(constant count : in natural) is
    begin
        for i in 1 to count loop
            wait until rising_edge(ACLK);
        end loop;
    end procedure;

begin
    uut : entity work.staged_mac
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

        ARESETN <= '1';
        wait_clks(2);

        -- Positive multiply and accumulate
        SD_AXIS_TDATA  <= x"0101";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TID    <= x"01";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000001"
            report "staged_mac failed basic positive multiply" severity error;
        assert MO_AXIS_TLAST = '1'
            report "staged_mac TLAST mismatch" severity error;
        assert MO_AXIS_TID = x"01"
            report "staged_mac TID mismatch" severity error;
        wait_clks(1);

        -- TUSER loads the accumulator to the new product value
        SD_AXIS_TDATA  <= x"0103";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '1';
        SD_AXIS_TID    <= x"02";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000003"
            report "staged_mac failed TUSER initialize" severity error;
        wait_clks(1);

        -- Followed by accumulation from reused accumulator state
        SD_AXIS_TDATA  <= x"0105";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TID    <= x"03";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000008"
            report "staged_mac failed accumulation after TUSER" severity error;
        wait_clks(1);

        -- Negative arithmetic and zero handling
        SD_AXIS_TDATA  <= x"02FF";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TID    <= x"04";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000006"
            report "staged_mac failed signed arithmetic" severity error;

        SD_AXIS_TDATA  <= x"0000";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TID    <= x"05";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        wait until rising_edge(ACLK);
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000006"
            report "staged_mac failed zero input handling" severity error;

        -- Backpressure check
        MO_AXIS_TREADY <= '0';
        SD_AXIS_TDATA  <= x"0102";
        SD_AXIS_TLAST  <= '1';
        SD_AXIS_TUSER  <= '0';
        SD_AXIS_TID    <= x"06";
        SD_AXIS_TVALID <= '1';
        wait until rising_edge(ACLK) and SD_AXIS_TREADY = '1';
        SD_AXIS_TVALID <= '0';
        wait_clks(2);
        assert SD_AXIS_TREADY = '0'
            report "staged_mac should stall when output is blocked" severity error;

        MO_AXIS_TREADY <= '1';
        wait until rising_edge(ACLK) and MO_AXIS_TVALID = '1';
        assert MO_AXIS_TDATA = x"00000008"
            report "staged_mac failed backpressure release" severity error;

        report "All staged_mac_tb checks completed successfully." severity note;
        wait;
    end process;

end architecture;
