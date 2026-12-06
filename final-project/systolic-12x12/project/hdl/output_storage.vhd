----------------------------------------------------------------------------------
-- Output Storage Unit
--
-- Gregory Ling, 2024
----------------------------------------------------------------------------------

library work;
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity output_storage is
    generic(
        DATA_WIDTH : integer := 32;
        BRAM_DATA_WIDTH : integer := 32;
        ADDR_WIDTH : integer := 32;
        BRAM_ADDR_WIDTH : integer := 32;
        DIM_WIDTH : integer := 8;
        C_TID_WIDTH : integer := 1
    );
    port(
        S_AXIS_TREADY : out std_logic;
        S_AXIS_TDATA  : in  std_logic_vector(DATA_WIDTH-1 downto 0);
        S_AXIS_TLAST  : in  std_logic;
        S_AXIS_TID    : in  std_logic_vector(C_TID_WIDTH-1 downto 0);
        S_AXIS_TVALID : in  std_logic;

        BRAM_addr : out std_logic_vector(32-1 downto 0);
        BRAM_din : out std_logic_vector(BRAM_DATA_WIDTH-1 downto 0);
        BRAM_dout : in std_logic_vector(BRAM_DATA_WIDTH-1 downto 0);
        BRAM_en : out std_logic;
        BRAM_we : out std_logic_vector((BRAM_DATA_WIDTH/8)-1 downto 0);
        BRAM_rst : out std_logic;
        BRAM_clk : out std_logic;

        last_lane : in std_logic_vector(C_TID_WIDTH-1 downto 0) := (others => '1');
        max_pooling : in std_logic;
        elements_per_channel : in std_logic_vector(ADDR_WIDTH-1 downto 0);
        output_w : in std_logic_vector(DIM_WIDTH-1 downto 0);
        output_h : in std_logic_vector(DIM_WIDTH-1 downto 0);
        initial_offset : in std_logic_vector(ADDR_WIDTH-1 downto 0);
        
        conv_complete : out std_logic;
        conv_idle : in std_logic;
        clk : in std_logic;
        rst : in std_logic
    );
end output_storage;

architecture Behavioral of output_storage is
    constant CHANNELS : positive := 2**C_TID_WIDTH;
    constant BYTES_PER_WORD : positive := BRAM_DATA_WIDTH / 8;
    type coordinates is array (0 to CHANNELS-1) of unsigned(DIM_WIDTH-1 downto 0);
    type addresses is array (0 to CHANNELS-1) of unsigned(ADDR_WIDTH-1 downto 0);
    type write_state is (accept_result, read_word, wait_for_read, write_word);

    signal state : write_state;
    signal x, y : coordinates;
    signal row_address, pixel_address : addresses;
    signal channel_done, inactive : std_logic_vector(CHANNELS-1 downto 0);
    constant ALL_CHANNELS_DONE : std_logic_vector(CHANNELS-1 downto 0) := (others => '1');
    signal word_address : unsigned(ADDR_WIDTH-1 downto 0);
    signal byte_lane : natural range 0 to BYTES_PER_WORD-1;
    signal new_sample : signed(DATA_WIDTH-1 downto 0);
    signal merge_max : std_logic;
begin
    skip_inactive : for i in 0 to CHANNELS-1 generate
        inactive(i) <= '1' when to_unsigned(i, last_lane'length) > unsigned(last_lane) else '0';
    end generate;

    S_AXIS_TREADY <= '1' when state = accept_result and conv_idle = '0'
                              and (channel_done or inactive) /= ALL_CHANNELS_DONE else '0';
    conv_complete <= '1' when state = accept_result and (channel_done or inactive) = ALL_CHANNELS_DONE else '0';

    BRAM_addr <= std_logic_vector(resize(word_address, BRAM_addr'length));
    BRAM_en <= '1' when state = read_word or state = write_word else '0';
    BRAM_we <= (others => '1') when state = write_word else (others => '0');
    BRAM_rst <= rst;
    BRAM_clk <= clk;

    -- Keep the other bytes in the BRAM word. The first pixel of each
    -- pooling window initializes its byte regardless of old BRAM data.
    merge_word : process(BRAM_dout, byte_lane, new_sample, merge_max)
        variable updated_word : std_logic_vector(BRAM_DATA_WIDTH-1 downto 0);
    begin
        updated_word := BRAM_dout;
        for lane in 0 to BYTES_PER_WORD-1 loop
            if byte_lane = lane then
                if merge_max = '0' or new_sample > signed(BRAM_dout(8*lane+7 downto 8*lane)) then
                    updated_word(8*lane+7 downto 8*lane) := std_logic_vector(resize(new_sample, 8));
                end if;
            end if;
        end loop;
        BRAM_din <= updated_word;
    end process;

    store_result : process(clk)
        variable ch : natural range 0 to CHANNELS-1;
        variable address : unsigned(ADDR_WIDTH-1 downto 0);
        variable lane : natural range 0 to BYTES_PER_WORD-1;
        variable last_x, last_y, start_pool_row, discard_pixel : boolean;
    begin
        if rising_edge(clk) then
            if rst = '1' or conv_idle = '1' then
                state <= accept_result;
                x <= (others => (others => '0'));
                y <= (others => (others => '0'));
                row_address <= (others => (others => '0'));
                pixel_address <= (others => (others => '0'));
                channel_done <= (others => '0');
            else
                case state is
                    when accept_result =>
                        if S_AXIS_TVALID = '1' and (channel_done or inactive) /= ALL_CHANNELS_DONE then
                            ch := to_integer(unsigned(S_AXIS_TID));
                            last_x := x(ch) = unsigned(output_w) - 1;
                            last_y := y(ch) = unsigned(output_h) - 1;
                            start_pool_row := max_pooling = '0' or y(ch)(0) = '1';
                            discard_pixel := max_pooling = '1' and
                                ((last_x and x(ch)(0) = '0') or (last_y and y(ch)(0) = '0'));

                            if not discard_pixel then
                                -- Select channel plane with constant multiples of its size.
                                address := unsigned(initial_offset) + pixel_address(ch);
                                for plane in 1 to CHANNELS-1 loop
                                    if ch >= plane then
                                        address := address + unsigned(elements_per_channel);
                                    end if;
                                end loop;
                                lane := to_integer(address mod BYTES_PER_WORD);
                                word_address <= address - lane;
                                byte_lane <= lane;
                                new_sample <= signed(S_AXIS_TDATA);
                                merge_max <= max_pooling and (x(ch)(0) or y(ch)(0));
                                state <= read_word;
                            end if;

                            if last_x then
                                x(ch) <= (others => '0');
                                y(ch) <= y(ch) + 1;
                                if start_pool_row then
                                    if max_pooling = '1' then
                                        address := row_address(ch) + resize(shift_right(unsigned(output_w), 1), ADDR_WIDTH);
                                    else
                                        address := row_address(ch) + resize(unsigned(output_w), ADDR_WIDTH);
                                    end if;
                                    row_address(ch) <= address;
                                    pixel_address(ch) <= address;
                                else
                                    pixel_address(ch) <= row_address(ch);
                                end if;
                                if last_y then
                                    channel_done(ch) <= '1';
                                end if;
                            else
                                x(ch) <= x(ch) + 1;
                                if max_pooling = '0' or x(ch)(0) = '1' then
                                    pixel_address(ch) <= pixel_address(ch) + 1;
                                end if;
                            end if;
                        end if;

                    when read_word => state <= wait_for_read;
                    when wait_for_read => state <= write_word;
                    when write_word => state <= accept_result;
                end case;
            end if;
        end if;
    end process;
end Behavioral;
