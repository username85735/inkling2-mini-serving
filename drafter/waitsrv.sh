#!/bin/bash
# waitsrv.sh LOG : wait for "fired up" or Traceback
for i in $(seq 1 400); do grep -q 'fired up' $1 && { echo UP; exit 0; }; grep -q Traceback $1 && { echo FAIL; exit 1; }; sleep 3; done; echo TIMEOUT
