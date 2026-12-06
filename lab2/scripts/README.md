# Lab 2 board support

This directory contains the Tcl options and C++ support programs for the course ZedBoard setup. Use the matching hardware XSA when importing the application into Vitis.

- [File-transfer application](file_transfer/main.cpp) accepts model and input files on the board.
- [SD-card test](sdcard_test/main.cpp) checks storage independently of inference.
- [Tcl options](common_args.tcl) describe command-line arguments for the course tools.

The full workspace and host launchers depend on the original lab environment.
