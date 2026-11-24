-------------------------------------------------------------------------
-- tb_mac.vhd
-- Self-checking AXI-Stream testbench for staged_mac and piped_mac.
--
-- Select the DUT with the generic:
--   USE_PIPED = false -> staged_mac   (default)
--   USE_PIPED = true  -> piped_mac
-- Questa:  vsim -gUSE_PIPED=true work.tb_mac
-- Vivado:  set the generic in Simulation Settings (xsim.simulate.xsim.more_options
--          -generic_top "USE_PIPED=true").
--
-- A scoreboard watches the interfaces every clock edge. It keeps its own
-- reference accumulator (integers, independent of the DUT), pushes an expected
-- result for every accepted input beat, and checks every accepted output beat
-- (data, TLAST, TID). It also checks that the output stays stable while stalled.
--
-- Reference rule: acc restarts if TUSER='1' or if the previous accepted beat
-- had TLAST (or after reset); otherwise acc += a*b. One output per input beat.
-------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.math_real.all;

entity tb_mac is
  generic (
    USE_PIPED    : boolean := false;
    C_DATA_WIDTH : integer := 8
  );
end tb_mac;

architecture sim of tb_mac is
  constant W          : integer := C_DATA_WIDTH;
  constant CLK_PERIOD : time    := 10 ns;

  signal clk     : std_logic := '0';
  signal aresetn : std_logic := '0';
  signal done    : boolean   := false;

  signal sd_tready : std_logic;
  signal sd_tdata  : std_logic_vector(2*W-1 downto 0) := (others => '0');
  signal sd_tlast  : std_logic := '0';
  signal sd_tuser  : std_logic := '0';
  signal sd_tvalid : std_logic := '0';
  signal sd_tid    : std_logic_vector(7 downto 0) := (others => '0');

  signal mo_tvalid : std_logic;
  signal mo_tdata  : std_logic_vector(31 downto 0);
  signal mo_tlast  : std_logic;
  signal mo_tready : std_logic := '1';
  signal mo_tid    : std_logic_vector(7 downto 0);

  signal ready_prob : real    := 1.0;   -- probability the output side is ready
  signal q_count    : integer := 0;     -- expected results not yet seen
  signal n_checked  : integer := 0;     -- output beats verified
  signal n_errors   : integer := 0;
begin

  ---------------------------------------------------------------- clock
  clk_gen : process
  begin
    while not done loop
      clk <= '0'; wait for CLK_PERIOD/2;
      clk <= '1'; wait for CLK_PERIOD/2;
    end loop;
    wait;
  end process;

  ---------------------------------------------------------------- DUT
  gen_staged : if not USE_PIPED generate
    dut : entity work.staged_mac
      generic map (C_DATA_WIDTH => W)
      port map (
        ACLK => clk, ARESETN => aresetn,
        SD_AXIS_TREADY => sd_tready, SD_AXIS_TDATA => sd_tdata,
        SD_AXIS_TLAST => sd_tlast, SD_AXIS_TUSER => sd_tuser,
        SD_AXIS_TVALID => sd_tvalid, SD_AXIS_TID => sd_tid,
        MO_AXIS_TVALID => mo_tvalid, MO_AXIS_TDATA => mo_tdata,
        MO_AXIS_TLAST => mo_tlast, MO_AXIS_TREADY => mo_tready,
        MO_AXIS_TID => mo_tid);
  end generate;

  gen_piped : if USE_PIPED generate
    dut : entity work.piped_mac
      generic map (C_DATA_WIDTH => W)
      port map (
        ACLK => clk, ARESETN => aresetn,
        SD_AXIS_TREADY => sd_tready, SD_AXIS_TDATA => sd_tdata,
        SD_AXIS_TLAST => sd_tlast, SD_AXIS_TUSER => sd_tuser,
        SD_AXIS_TVALID => sd_tvalid, SD_AXIS_TID => sd_tid,
        MO_AXIS_TVALID => mo_tvalid, MO_AXIS_TDATA => mo_tdata,
        MO_AXIS_TLAST => mo_tlast, MO_AXIS_TREADY => mo_tready,
        MO_AXIS_TID => mo_tid);
  end generate;

  ---------------------------------------------------------------- output-side ready driver
  rdy_gen : process
    variable s1 : positive := 13;
    variable s2 : positive := 29;
    variable r  : real;
  begin
    while not done loop
      wait until rising_edge(clk);
      uniform(s1, s2, r);
      if r < ready_prob then mo_tready <= '1'; else mo_tready <= '0'; end if;
    end loop;
    wait;
  end process;

  ---------------------------------------------------------------- scoreboard
  check : process (clk)
    type iarr is array (0 to 63) of integer;
    variable q_data, q_last, q_id : iarr;
    variable head, tail, cnt : integer := 0;
    variable ref_acc   : integer := 0;
    variable ref_first : boolean := true;
    variable a, b, prod : integer;
    variable errs, checked : integer := 0;
    variable p_ov, p_or : std_logic := '0';
    variable p_od : std_logic_vector(31 downto 0) := (others => '0');
    variable p_ol : std_logic := '0';
  begin
    if rising_edge(clk) then
      if aresetn = '0' then
        head := 0; tail := 0; cnt := 0;
        ref_acc := 0; ref_first := true;
        p_ov := '0'; p_or := '0';
      else
        -- stability: valid output not accepted must be held unchanged
        if p_ov = '1' and p_or = '0' then
          if not (mo_tvalid = '1' and mo_tdata = p_od and mo_tlast = p_ol) then
            report "Output changed or was dropped while stalled" severity error;
            errs := errs + 1;
          end if;
        end if;

        -- output handshake (older data, so pop before push)
        if mo_tvalid = '1' and mo_tready = '1' then
          if cnt = 0 then
            report "Unexpected output beat (none expected)" severity error;
            errs := errs + 1;
          else
            if mo_tdata /= std_logic_vector(to_signed(q_data(head), 32)) then
              report "DATA mismatch: expected " & integer'image(q_data(head)) &
                     " got " & integer'image(to_integer(signed(mo_tdata)))
                     severity error;
              errs := errs + 1;
            end if;
            if mo_tlast /= std_logic'val(2 + q_last(head)) then  -- '0'=2, '1'=3
              report "TLAST mismatch on output beat " & integer'image(checked)
                     severity error;
              errs := errs + 1;
            end if;
            if to_integer(unsigned(mo_tid)) /= q_id(head) then
              report "TID mismatch on output beat " & integer'image(checked)
                     severity error;
              errs := errs + 1;
            end if;
            head := (head + 1) mod 64;
            cnt  := cnt - 1;
            checked := checked + 1;
          end if;
        end if;

        -- input handshake -> reference model
        if sd_tvalid = '1' and sd_tready = '1' then
          a := to_integer(signed(sd_tdata(W-1 downto 0)));
          b := to_integer(signed(sd_tdata(2*W-1 downto W)));
          prod := a * b;
          if sd_tuser = '1' or ref_first then
            ref_acc := prod;
          else
            ref_acc := ref_acc + prod;
          end if;
          ref_first := (sd_tlast = '1');
          if cnt >= 64 then
            report "Scoreboard queue overflow" severity failure;
          end if;
          q_data(tail) := ref_acc;
          if sd_tlast = '1' then q_last(tail) := 1; else q_last(tail) := 0; end if;
          q_id(tail)   := to_integer(unsigned(sd_tid));
          tail := (tail + 1) mod 64;
          cnt  := cnt + 1;
        end if;

        p_ov := mo_tvalid; p_or := mo_tready; p_od := mo_tdata; p_ol := mo_tlast;
      end if;
      q_count   <= cnt;
      n_checked <= checked;
      n_errors  <= errs;
    end if;
  end process;

  ---------------------------------------------------------------- stimulus
  stim : process
    constant MINV : integer := -(2**(W-1));
    constant MAXV : integer :=   2**(W-1) - 1;
    variable s1 : positive := 7;
    variable s2 : positive := 11;
    variable r  : real;
    variable gap_prob : real := 0.0;
    variable a, b, len : integer;
    variable usr, lst : std_logic;

    procedure idle (n : integer) is
    begin
      for i in 1 to n loop wait until rising_edge(clk); end loop;
    end procedure;

    -- drive one beat and wait until it is accepted
    procedure send (av, bv : integer; user, last : std_logic; id : integer) is
      variable rr : real;
    begin
      sd_tdata  <= std_logic_vector(to_signed(bv, W)) & std_logic_vector(to_signed(av, W));
      sd_tuser  <= user;
      sd_tlast  <= last;
      sd_tid    <= std_logic_vector(to_unsigned(id mod 256, 8));
      sd_tvalid <= '1';
      loop
        wait until rising_edge(clk);
        exit when sd_tready = '1';
      end loop;
      sd_tvalid <= '0';
      uniform(s1, s2, rr);
      if rr < gap_prob then
        uniform(s1, s2, rr);
        idle(1 + integer(floor(rr * 4.0)));
      end if;
    end procedure;

    procedure rand_val (variable v : out integer) is
      variable rr : real;
    begin
      uniform(s1, s2, rr);
      if rr < 0.08 then
        v := MINV;
      elsif rr < 0.16 then
        v := MAXV;
      elsif rr < 0.20 then
        v := 0;
      else
        uniform(s1, s2, rr);
        v := MINV + integer(floor(rr * real(MAXV - MINV + 1)));
      end if;
    end procedure;

    procedure drain is
      variable guard : integer := 0;
    begin
      idle(10);
      while q_count > 0 and guard < 2000 loop
        wait until rising_edge(clk);
        guard := guard + 1;
      end loop;
      assert q_count = 0 report "Timed out waiting for outputs to drain" severity error;
    end procedure;

    variable n_long : integer;
  begin
    -- reset
    aresetn <= '0';
    idle(5);
    aresetn <= '1';
    idle(3);

    ---------------- T1: hand-worked single-beat packets (TUSER=1, TLAST=1)
    report "T1: extreme single products";
    send(MINV, MINV, '1', '1', 1);   --  (-128)*(-128) =  16384
    send(MINV, MAXV, '1', '1', 2);   --  (-128)*( 127) = -16256
    send(MAXV, MAXV, '1', '1', 3);   --  ( 127)*( 127) =  16129
    send(0,    MAXV, '1', '1', 4);   --  0
    send(-1,   1,    '1', '1', 5);   --  -1
    drain;

    ---------------- T2: multi-beat packet, running sum
    report "T2: 5-beat packet";
    send( 3,  4, '1', '0', 10);      -- 12
    send(-5,  6, '0', '0', 10);      -- 12-30 = -18
    send( 7, -8, '0', '0', 10);      -- -18-56 = -74
    send(MINV, MINV, '0', '0', 10);  -- -74+16384 = 16310
    send( 1,  1, '0', '1', 10);      -- 16311, TLAST
    drain;

    ---------------- T3: back-to-back packets, TUSER never set (first-flag test)
    report "T3: back-to-back packets without TUSER";
    send(2, 3, '0', '0', 11);        -- starts new stream after previous TLAST: 6
    send(4, 5, '0', '1', 11);        -- 26, TLAST
    send(9, 9, '0', '0', 12);        -- restarts: 81
    send(1, 1, '0', '1', 12);        -- 82, TLAST
    drain;

    ---------------- T4: TUSER in the middle of a stream
    report "T4: TUSER mid-stream restart";
    send(10, 10, '1', '0', 13);      -- 100
    send(10, 10, '0', '0', 13);      -- 200
    send( 5,  5, '1', '0', 13);      -- restart: 25
    send( 1,  1, '0', '1', 13);      -- 26, TLAST
    drain;

    ---------------- T5: reset in the middle of a packet
    report "T5: reset mid-packet";
    send(10, 10, '1', '0', 20);
    send(20, 20, '0', '0', 20);
    send(30, 30, '0', '0', 20);
    aresetn <= '0';
    idle(3);
    aresetn <= '1';
    idle(3);
    send(2, 3, '0', '0', 21);        -- must restart after reset: 6
    send(4, 5, '0', '1', 21);        -- 26, TLAST
    drain;

    ---------------- T6: random data, random TVALID gaps, random output stalls
    report "T6: random stress with stalls";
    ready_prob <= 0.5;
    gap_prob   := 0.3;
    for p in 1 to 400 loop
      uniform(s1, s2, r);
      len := 1 + integer(floor(r * 16.0));
      for i in 1 to len loop
        rand_val(a);
        rand_val(b);
        usr := '0';
        if i = 1 then
          uniform(s1, s2, r);
          if r < 0.25 then usr := '1'; end if;
        else
          uniform(s1, s2, r);
          if r < 0.03 then usr := '1'; end if;
        end if;
        if i = len then lst := '1'; else lst := '0'; end if;
        send(a, b, usr, lst, p);
      end loop;
    end loop;
    drain;

    ---------------- T7: output mostly blocked (long stalls, ~20 cycles on average)
    report "T7: long output stalls";
    ready_prob <= 0.05;
    gap_prob   := 0.0;
    for i in 1 to 20 loop
      send(i, -i, '0', '0', 30);     -- master keeps offering; DUT must back-pressure
    end loop;
    send(1, 1, '0', '1', 30);        -- TLAST
    ready_prob <= 1.0;
    drain;

    ---------------- T8: worst-case accumulation, no overflow (W = 8 only)
    if W = 8 then
      report "T8: 131071 x (-128*-128) accumulation, must not overflow";
      ready_prob <= 1.0;
      gap_prob   := 0.0;
      n_long := 131071;              -- floor((2**31 - 1) / 2**14)
      for i in 1 to n_long loop
        if i = 1 then usr := '1'; else usr := '0'; end if;
        if i = n_long then lst := '1'; else lst := '0'; end if;
        send(MINV, MINV, usr, lst, 99);
      end loop;
      drain;
    end if;

    ---------------- summary
    idle(20);
    if n_errors = 0 and n_checked > 0 then
      report "*** ALL TESTS PASSED (" & integer'image(n_checked) & " output beats checked) ***";
    else
      report "*** TESTS FAILED: " & integer'image(n_errors) & " errors, " &
             integer'image(n_checked) & " beats checked ***" severity error;
    end if;
    done <= true;
    wait;
  end process;

  ---------------------------------------------------------------- watchdog
  watchdog : process
  begin
    wait for 200 ms;
    if not done then
      report "Simulation watchdog timeout" severity failure;
    end if;
    wait;
  end process;

end sim;
