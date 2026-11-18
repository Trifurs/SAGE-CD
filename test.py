"""Explicit test evaluation of already selected weights."""
import sys
from evaluate import main
if __name__ == '__main__':
    main(['--split', 'test', *sys.argv[1:]])
