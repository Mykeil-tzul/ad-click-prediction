"""Build an offline report explorer from measured benchmark artifacts."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    reports={name:json.loads((ROOT/'reports'/folder/'metrics.json').read_text()) for name,folder in [('Synthetic chronological example',''),('Historical real-data sample','real')]}
    for report in reports.values():report.setdefault('split_protocol','Chronological UTC-date holdouts')
    template=(ROOT/'dashboard.html').read_text()
    (ROOT/'reports/index.html').write_text(template.replace('__RESULTS__',json.dumps(reports).replace('<','\\u003c')))
