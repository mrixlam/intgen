#!/bin/bash
# CRITICAL: Regenerate intermediate file after fixing build cache

echo "=========================================================================="
echo "STEP 1: Remove old intermediate file"
echo "=========================================================================="
rm -f /Users/mrislam/mpas/data/metdata/ifsml/IFS:2024-09-17_00
echo "✓ Removed old file"
echo ""

echo "=========================================================================="
echo "STEP 2: Run your intgen command to regenerate intermediate file"
echo "=========================================================================="
echo ""
echo "Please run your intgen command now, for example:"
echo ""
echo "  intgen --date 2024-09-17 --hour 0 \\"
echo "         --input /path/to/ecmwf/data \\"
echo "         --output /Users/mrislam/mpas/data/metdata/ifsml \\"
echo "         [other options...]"
echo ""
echo "After regeneration, run this script again to verify the output."
echo ""

if [ ! -f /Users/mrislam/mpas/data/metdata/ifsml/IFS:2024-09-17_00 ]; then
    echo "⚠️  Intermediate file not found - please run intgen first"
    exit 0
fi

echo "=========================================================================="
echo "STEP 3: Verify the new intermediate file"  
echo "=========================================================================="
echo ""
echo "Checking TT field levels..."
python3 << 'EOF'
import struct

def read_fortran_record(f):
    size_bytes = f.read(4)
    if len(size_bytes) < 4:
        return None
    size = struct.unpack('>I', size_bytes)[0]
    data = f.read(size)
    size_check = f.read(4)
    if len(size_check) < 4 or struct.unpack('>I', size_check)[0] != size:
        return None
    return data

tt_levels = []
with open('/Users/mrislam/mpas/data/metdata/ifsml/IFS:2024-09-17_00', 'rb') as f:
    while True:
        ifv_data = read_fortran_record(f)
        if not ifv_data or len(ifv_data) < 4:
            break
        ifv = struct.unpack('>I', ifv_data)[0]
        if ifv != 5:
            continue
        
        char_header = read_fortran_record(f)
        if not char_header or len(char_header) < 144:
            break
        
        field_name = char_header[60:69].decode('ascii', errors='ignore').strip()
        xlvl = struct.unpack('>f', char_header[140:144])[0]
        
        proj_data = read_fortran_record(f)
        if not proj_data:
            break
        data_record = read_fortran_record(f)
        if not data_record:
            break
        
        if field_name == 'TT':
            tt_levels.append(xlvl)

print(f"TT field has {len(tt_levels)} levels")
if len(tt_levels) > 0:
    print(f"  First 5: {tt_levels[:5]}")
    print(f"  Last 5:  {tt_levels[-5:]}")
    
    if tt_levels[0] < tt_levels[-1]:
        print("\n✓ CORRECT: TT levels are ASCENDING (TOA first)")
    else:
        print("\n❌ WRONG: TT levels are DESCENDING (surface first)")
    
    if len(tt_levels) == 137:
        print("✓ CORRECT: TT has 137 levels (no extra surface level)")
    else:
        print(f"❌ WRONG: TT has {len(tt_levels)} levels (expected 137)")
EOF

echo ""
echo "✓ Verification complete!"
echo ""
echo "If all checks passed, you can now run init_atmosphere with the new file."
