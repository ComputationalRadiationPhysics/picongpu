#!/bin/bash
# BEGIN-PIC-DEPS-CUSTOM-SCRIPT
# Override the preset's installer with a local script for a single invocation.
uvx --from picongpu pic-deps check --script "$HOME/my_dependencies_autoinstall.sh"
uvx --from picongpu pic-deps install --script "$HOME/my_dependencies_autoinstall.sh"
# END-PIC-DEPS-CUSTOM-SCRIPT
