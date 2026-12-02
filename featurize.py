"""Render the benchmark and extract frozen foundation-model features (DINOv2-S/14 and CLIP ViT-B/32, ONNX)."""
import numpy as np, onnxruntime as ort, time, sys, pickle
from multiprocessing import Pool
from render import render, CROPS, sample_times

N_PER_CROP = 1600
MEAN_D, STD_D = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
MEAN_C, STD_C = np.array([0.4815, 0.4578, 0.4082]), np.array([0.2686, 0.2613, 0.2758])


def job(args):
    crop, t, seed, shift = args
    return np.asarray(render(crop, t, seed, shift=shift))


def specs(shift=None, n=N_PER_CROP, base=0):
    out = []
    for ci, crop in enumerate(CROPS):
        rng = np.random.default_rng(1000 * ci + 7 + base)
        ts = sample_times(n, rng)
        out += [(crop, float(t), 10 ** 6 * (ci + 1) + base + i, shift) for i, t in enumerate(ts)]
    return out


def embed(imgs, sess, mean, std, name, keep_tokens=False):
    outs = []
    for i in range(0, len(imgs), 32):
        x = ((imgs[i:i + 32].astype(np.float32) / 255.0 - mean) / std).transpose(0, 3, 1, 2).astype(np.float32)
        o = sess.run(None, {'pixel_values': x})[0]
        if o.ndim == 3:
            o = np.concatenate([o[:, 0], o[:, 1:].mean(1)], 1)
        outs.append(o)
    return np.concatenate(outs)


def main(shift=None, n=N_PER_CROP, base=0, tag='main'):
    sp = specs(shift, n, base)
    t0 = time.time()
    with Pool(2) as p:
        imgs = np.stack(p.map(job, sp, chunksize=16))
    print('render', len(imgs), round(time.time() - t0), flush=True)
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    dino = ort.InferenceSession('models/dino_small.onnx', so, providers=['CPUExecutionProvider'])
    clip = ort.InferenceSession('models/clip_vision_model.onnx', so, providers=['CPUExecutionProvider'])
    t0 = time.time(); h = embed(imgs, dino, MEAN_D, STD_D, 'dino')
    dcls, dmean = h[:, :384], h[:, 384:]
    print('dino', round(time.time() - t0), flush=True)
    t0 = time.time(); c = embed(imgs, clip, MEAN_C, STD_C, 'clip'); print('clip', round(time.time() - t0), flush=True)
    meta = dict(crop=np.array([s[0] for s in sp]), t=np.array([s[1] for s in sp]), seed=np.array([s[2] for s in sp]))
    meta['stage'] = np.floor(meta['t']).astype(int)
    pickle.dump(dict(meta=meta, dino_cls=dcls.astype(np.float32), dino_mean=dmean.astype(np.float32), clip=c.astype(np.float32)), open(f'feats_{tag}.pkl', 'wb'))
    np.save(f'thumbs_{tag}.npy', imgs[::50])


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        main(n=8, tag='tiny')
    elif len(sys.argv) > 1:
        main(shift=sys.argv[1], n=300, base=500000, tag=sys.argv[1])
    else:
        main()
