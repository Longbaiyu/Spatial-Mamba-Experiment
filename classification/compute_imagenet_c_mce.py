import json, os, argparse
CORRUPTIONS = [
    'gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur',
    'snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression',
    'speckle_noise','gaussian_blur','spatter','saturate'
]

def avg_error(path):
    data = json.load(open(path))
    return sum((100.0 - float(v['acc1'])) for v in data.values()) / len(data)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--log_dir', default='./imagenet_c_logs')
    p.add_argument('--model_name', required=True)
    p.add_argument('--baseline_name', default='resnet50')
    args = p.parse_args()
    ces = []
    print('corruption	model_error	baseline_error	CE')
    for c in CORRUPTIONS:
        mp = os.path.join(args.log_dir, f'{args.model_name}_{c}.json')
        bp = os.path.join(args.log_dir, f'{args.baseline_name}_{c}.json')
        if not os.path.exists(mp) or not os.path.exists(bp):
            print(f'missing pair for {c}')
            continue
        me = avg_error(mp)
        be = avg_error(bp)
        ce = 100.0 * me / max(be, 1e-8)
        ces.append(ce)
        print(f'{c}	{me:.3f}	{be:.3f}	{ce:.3f}')
    if ces:
        print(f'
mCE: {sum(ces)/len(ces):.3f}')
    else:
        print('No comparable results found.')

if __name__ == '__main__':
    main()
