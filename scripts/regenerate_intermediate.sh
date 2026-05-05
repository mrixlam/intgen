#!/bin/bash
# Regenerate intermediate file with pressure ordering fix

echo "========================================================================"
echo "Step 1: Backup old intermediate file (if it exists)"
echo "========================================================================"
if [ -f /Users/mrislam/mpas/data/metdata/ifsml/IFS:2024-09-17_00 ]; then
    mv /Users/mrislam/mpas/data/metdata/ifsml/IFS:2024-09-17_00 \
       /Users/mrislam/mpas/data/metdata/ifsml/IFS:2024-09-17_00.old
    echo "✓ Backed up old file to IFS:2024-09-17_00.old"
else
    echo "  No existing file found"
fi

echo ""
echo "========================================================================"
echo "Step 2: Regenerate intermediate file with FIXED intgen code"
echo "========================================================================"
echo "Running intgen command..."
echo ""

# TODO: Replace with your actual intgen command
# Example:
# intgen --date 2024-09-17 --hour 0 --input-path /path/to/ecmwf/data --output-path /Users/mrislam/mpas/data/metdata/ifsml

echo "⚠️  PLEASE RUN YOUR INTGEN COMMAND HERE ⚠️"
echo ""
echo "Expected command format:"
echo "  intgen [your options] --output-path /Users/mrislam/mpas/data/metdata/ifsml"

echo ""
echo "========================================================================"
echo "Step 3: Verify pressure ordering in NEW file"
echo "========================================================================"
if [ -f /Users/mrislam/mpas/data/metdata/ifsml/IFS:2024-09-17_00 ]; then
    echo "Checking pressure field ordering..."
    python3 /Users/mrislam/mpas/intgen/scripts/check_pressure_levels.py \
            /Users/mrislam/mpas/data/metdata/ifsml/IFS:2024-09-17_00 | tail -20
    
    echo ""
    echo "✓ Check complete!"
    echo "  Expected: xlvl should INCREASE from ~1 Pa (TOA) to ~1,200,000 Pa (surface)"
else
    echo "❌ File not found - please run intgen first"
fi
