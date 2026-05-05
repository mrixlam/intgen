import struct
import numpy as np

def read_rec(f):
    s = f.read(4)
    if len(s) < 4: return None
    sz = struct.unpack('>I', s)[0]
    d = f.read(sz)
    f.read(4)
    return d if len(d) == sz else None

with open('output/IFS:2024-09-17_00', 'rb') as f:
    all_hgt = []
    for i in range(1000):
        ifv = read_rec(f)
        if not ifv or len(ifv) < 4: break
        if struct.unpack('>I', ifv)[0] != 5: break
        
        hdr = read_rec(f)
        if not hdr or len(hdr) < 144: break
        
        fname = hdr[60:69].decode('ascii', errors='ignore').strip()
        xlvl = struct.unpack('>f', hdr[140:144])[0]
        
        read_rec(f)  # proj
        read_rec(f)  # flag
        data = read_rec(f)  # data
        
        if fname in ('HGT', 'GHT'):
            vals = np.array(struct.unpack(f'>{len(data)//4}f', data))
            all_hgt.append({
                'xlvl': xlvl,
                'min': float(np.min(vals)),
                'max': float(np.max(vals)),
                'mean': float(np.mean(vals))
            })
    
    print(f"Found {len(all_hgt)} HGT fields\n")
    print("First 5 HGT fields (as written in file):")
    for i, h in enumerate(all_hgt[:5]):
        print(f"  {i+1}. xlvl={h['xlvl']:10.2f}, mean={h['mean']:10.1f}m, range=[{h['min']:8.1f}, {h['max']:8.1f}]m")
    
    print("\nLast 5 HGT fields (as written in file):")
    for i, h in enumerate(all_hgt[-5:]):
        print(f"  {len(all_hgt)-4+i}. xlvl={h['xlvl']:10.2f}, mean={h['mean']:10.1f}m, range=[{h['min']:8.1f}, {h['max']:8.1f}]m")
    
    print(f"\n{'='*70}")
    print("Analysis:")
    print(f"{'='*70}")
    print(f"First HGT: xlvl={all_hgt[0]['xlvl']:.2f}, mean altitude={all_hgt[0]['mean']:.1f}m")
    print(f"Last HGT:  xlvl={all_hgt[-1]['xlvl']:.2f}, mean altitude={all_hgt[-1]['mean']:.1f}m")
    
    if all_hgt[0]['mean'] > all_hgt[-1]['mean']:
        print("\n✗ WRONG: First HGT is HIGHER than last HGT")
        print("  Writing TOA (high altitude) first, surface (low altitude) last")
        print("  MPAS expects: Surface (low altitude) FIRST, TOA (high altitude) LAST")
    else:
        print("\n✓ CORRECT: First HGT is LOWER than last HGT")
        print("  Writing surface (low altitude) first, TOA (high altitude) last")
