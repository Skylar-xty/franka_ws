#!/usr/bin/env python3
"""ROS node entry point — delegates to franka.online_filter.main()."""
from franka.online_filter import main

if __name__ == "__main__":
    main()
