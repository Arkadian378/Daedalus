"""Run AlphaZero training as a child of the hub, stoppable like Ctrl+C.

On Windows the hub stops it with CTRL_BREAK (the only signal that reaches a
child process group); here that becomes a KeyboardInterrupt, so the training
loop exits exactly as with Ctrl+C in a terminal: the finished iterations are
already saved and ``--resume`` continues from there.
"""
import signal
import sys


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)  # even if the parent ignored Ctrl+C
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    from train import alphazero
    alphazero.main(sys.argv[1:])


if __name__ == "__main__":  # guard: spawn workers re-import this file
    main()
