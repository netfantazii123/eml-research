"""A trivial job for the queue test: appends its id to a file."""
import os
import sys
import time

if __name__ == '__main__':
    out, jid = sys.argv[1], sys.argv[2]
    with open(out, 'a') as f:
        f.write(jid + '\n')
    time.sleep(0.05)
