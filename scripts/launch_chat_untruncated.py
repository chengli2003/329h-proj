#!/usr/bin/env python3
"""Launch the native-chat validation-only experiment with no content truncation.

The 8192-token safety limit raises on overflow instead of removing tokens.
All optimizer and adapter settings match the prior 2048-token chat run.
"""
from launch_chat_experiment import main


if __name__ == '__main__':
    main(untruncated=True)
