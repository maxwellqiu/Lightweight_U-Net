"""Summarise the CPU and GPU timing sessions (notebook 6) into the numbers used in the paper."""
import glob, json, statistics as st
M = ['U-Net', 'Attention U-Net', 'ResNet18-UNet', 'MobileNetV2-UNet']
for mode in ('cpu', 'gpu'):
    S = [json.load(open(f)) for f in sorted(glob.glob(f'{mode}_session_*.json'))]
    print(f'== {mode.upper()}: {len(S)} sessions ==')
    for s in S:
        e = s['env']; r = s[mode]['MobileNetV2-UNet']['median_ms'] / s[mode]['ResNet18-UNet']['median_ms']
        print(f"  {e['session_id']} {e['cpu']} x{e['logical_cpus']} {e['gpu']}: MBv2/R18 = {100*r:.1f}%")
    print(f"  {'model':18s} median of session medians [min, max]   per-session IQRs")
    for m in M:
        med = [s[mode][m]['median_ms'] for s in S]
        iqr = ', '.join(f"[{s[mode][m]['q1_ms']:.1f}, {s[mode][m]['q3_ms']:.1f}]" for s in S)
        print(f"  {m:18s} {st.median(med):7.2f} [{min(med):.2f}, {max(med):.2f}]   {iqr}")
    rat = [s[mode]['MobileNetV2-UNet']['median_ms'] / s[mode]['ResNet18-UNet']['median_ms'] for s in S]
    print(f"  MBv2/R18 ratio range: {100*min(rat):.1f}-{100*max(rat):.1f}%  (median {100*st.median(rat):.1f}%)\n")
