-- Top-level wrapper: runs tb_mac against piped_mac.
-- In Vivado, set THIS entity as the simulation top.
library ieee;
use ieee.std_logic_1164.all;

entity tb_piped_mac is
end tb_piped_mac;

architecture sim of tb_piped_mac is
begin
  u_tb : entity work.tb_mac
    generic map (USE_PIPED => true, C_DATA_WIDTH => 8);
end sim;
