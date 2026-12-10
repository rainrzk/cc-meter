"""python -m cc_meter chart.aff [more.aff ...] [--details] [--weights FILE]"""
import argparse,json
from pathlib import Path
from . import predict,load_weights

parser=argparse.ArgumentParser(description='whitebox model: five axes and CC')
parser.add_argument('charts',nargs='+')
parser.add_argument('--weights')
parser.add_argument('--details',action='store_true',help='Include selected segment levels')
args=parser.parse_args();weights=load_weights(args.weights)
for path in args.charts:
    result=predict(Path(path),weights)
    output=dict(file=path,**result) if args.details else dict(file=path,model=result['model'],cc=result['cc'],**result['axes'])
    print(json.dumps(output,allow_nan=False))
