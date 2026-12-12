#!/bin/bash
# Figures 1, 2 and 4 of the paper, rendered with OVITO (adopted 2026-12-12 in place of the matplotlib vector versions).
#   step 1  project venv (numba):      fig_ovito_dump.py   -> figures/ovito/geometry.json
#   step 2  structviz venv (OVITO 3.17): fig_ovito_render.py -> figures/fig1_lattices, fig2_snapshots, fig4_constructions
# Interpreters and the libOpenGL directory can be set with PY_SIM, PY_OVITO and OVITO_LIBGL. Headless OVITO needs
# libOpenGL.so.0 on LD_LIBRARY_PATH (author's machine: see ~/.venvs/structviz/README_OVITO.md).
# The vector versions come from fig_schematic.py; write them to figures/vector/, never to figures/, or they overwrite
# these:   python fig_schematic.py ../../figures/vector
set -e
cd "$(dirname "$0")"
OUT=../../figures
PY_SIM=${PY_SIM:-$HOME/.venvs/edlmc/bin/python}                       # numpy, numba, matplotlib
PY_OVITO=${PY_OVITO:-$HOME/.venvs/structviz/bin/python}              # ovito 3.17 (pip), matplotlib
OVITO_LIBGL=${OVITO_LIBGL:-$HOME/.venvs/structviz/syslib/root/usr/lib/x86_64-linux-gnu}   # dir with libOpenGL.so.0
NUMBA_NUM_THREADS=1 nice -n 10 "$PY_SIM" fig_ovito_dump.py "$OUT/ovito/geometry.json"
LD_LIBRARY_PATH=$OVITO_LIBGL${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
    nice -n 10 "$PY_OVITO" fig_ovito_render.py "$OUT/ovito/geometry.json" "$OUT" 2>&1 \
    | grep -v -E 'VkInstanceCreateInfo|apiVersion'
