import json,csv
from pathlib import Path
R=Path(__file__).resolve().parent
r=json.loads((R/'validation_report.json').read_text())
if r['status']!='complete':raise SystemExit('Validation is not complete yet')
images=r['images']
with (R/'image_checks.csv').open('w',newline='') as f:
 keys=['SAMPLE_KEY','BROAD_SAMPLE','CPD_NAME','PLATE','WELL','STATE','SPLIT','path','shape','dtype','min','max','finite','expected_shape','in_0_255_range','sha256']
 w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore',lineterminator=chr(10));w.writeheader();w.writerows(images)
text=['# CellFlux input validation','', 'Validated images: '+str(len(images)), 'Shape check: '+str(r['shape_check_passed']), 'Range check: '+str(r['range_check_passed']), 'Archive bytes consumed in final run: '+str(r['archive_bytes_read']), '', '| Treatment | Plate | State | Shape | Dtype | Pixel range |', '|---|---|---|---|---|---|']
for x in images:text.append('| '+ ' | '.join(map(str,[x['CPD_NAME'],x['PLATE'],x['STATE'],x['shape'],x['dtype'],str(x['min'])+' to '+str(x['max'])]))+' |')
text += ['', '## Limits', '- This is a technical input check of 20 treated and 4 control images, not a biological or model-performance evaluation.', '- Biological channel identities/order were not inferred from array indices.', '- Checkpoint loading and image generation were not run.', '- The images are test rows; train/test share wells in the official metadata.', '- Full outer archive CRC was not verified because extraction stops after finding all targets; per-image SHA256 hashes are recorded.', '- The original single-connection attempt was stopped before the parallel run; network transfer also includes that attempt and prefetched chunks.', '', '## Files', '- validate_images.py: extraction and checks', '- validation_report.json: manifest and detailed per-channel checks', '- image_checks.csv: compact table', '- images/: the 24 extracted npy files', '- environment-lock.txt: installed packages']
(R/'README.md').write_text(chr(10).join(text)+chr(10))
print('REPORT_READY',len(images),'images',sum(x['bytes'] for x in images),'saved image bytes')
print('shapes',sorted({str(x['shape']) for x in images}),'dtypes',sorted({x['dtype'] for x in images}))
print('range',min(x['min'] for x in images),max(x['max'] for x in images))
