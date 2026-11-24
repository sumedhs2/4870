#!/usr/bin/env python3
import argparse
from pathlib import Path
import math
import struct

CONVS = [(5,3,32, (1.0,.44,.30)), (5,32,32, (1.67,.03,.49)),
         (3,32,64, (4.17,.05,.69)), (3,64,64, (3.59,.03,.54)),
         (3,64,64, (3.62,.07,.54)), (3,64,128,(5.99,.13,.51))]
DENSE = [(2048,256,(9.14,.16,.56)),(256,200,(16.14,.57,1.32))]

def round_away(x):
    return math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)

def clamp8(x):
    return min(127,max(-128,int(x)))

def get_params(q):
    ixmax, ixavg, wxmax=q
    si=127./max(ixavg,abs(ixmax-ixavg));sw=127./wxmax
    sb=si*sw
    zi=clamp8(-round_away(ixavg*si))
    return si,sw,sb,zi

def read_floats(p, n):
    if not p.is_file():
        raise FileNotFoundError(f'Missing model file: {p}')
    data=p.read_bytes()
    if len(data)!=4*n:
        raise ValueError(f'{p}: expected exactly {4*n} bytes ({n} float32), received {len(data)}')
    return struct.unpack('<%df'%n, data)

def emit_array(f,typ,name,values,cols=16):
    f.write(f'static const {typ} {name}[{len(values)}] = {{\n')
    for i in range(0,len(values),cols):
        f.write('  '+', '.join(str(int(x)) for x in values[i:i+cols])+',\n')
    f.write('};\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--input-file',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('software/real_model_data.h'))
    a=p.parse_args()
    qps=[c[3] for c in CONVS]+[d[2] for d in DENSE]
    scal=[get_params(q) for q in qps]
    weights=[];biases=[];gains=[];next_zis=[]
    for l,(k,c,m,qp) in enumerate(CONVS):
        n=k*k*c*m; si,sw,sb,zi=scal[l]
        srcw=read_floats(a.model_dir/f'conv{l+1}_weights.bin',n)
        srcb=read_floats(a.model_dir/f'conv{l+1}_biases.bin',m)
        wq=[clamp8(round_away(x*sw)) for x in srcw]
        weights.extend(wq)
        fold=[]
        for j in range(m):
            sumW=sum(wq[i*m+j] for i in range(k*k*c))
            bq=round_away(srcb[j]*sb)-zi*sumW
            if not -2**31 <= bq < 2**31:raise OverflowError(f'conv{l+1}: bias overflow {bq}')
            fold.append(bq)
        biases.extend(fold+[0]*(128-m))
        target_si,target_sw,target_sb,target_zi=scal[l+1]
        gains.append(target_si/sb)
        next_zis.append(target_zi)
    dense_w=[];dense_b=[];dense_gains=[];dense_zis=[]
    for l,(cin,cout,q) in enumerate(DENSE):
        si,sw,sb,zi=scal[l+6]
        srcw=read_floats(a.model_dir/f'dense{l+1}_weights.bin',cin*cout)
        srcb=read_floats(a.model_dir/f'dense{l+1}_biases.bin',cout)
        wq=[clamp8(round_away(x*sw)) for x in srcw]
        bq=[]
        for j in range(cout):
            folded=round_away(srcb[j]*sb)-zi*sum(wq[i*cout+j] for i in range(cin))
            if not -2**31<=folded<2**31:raise OverflowError(f'dense{l+1} bias overflow')
            bq.append(folded)
        dense_w.append(wq);dense_b.append(bq)
        if l==0:
            dense_gains.append(scal[7][0]/sb);dense_zis.append(scal[7][3])
        else:
            dense_gains.append(1.0/sb);dense_zis.append(0)
    img=read_floats(a.input_file,64*64*3)
    si,sw,sb,zi=scal[0]
    imgq=[clamp8(round_away(x*si)+zi) for x in img]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w') as f:
        f.write('/* Generated from actual external *.bin files by export_course_model.py.\n'
                '   INT8 quantization and folded zero-point bias; not fp32-equivalent. */\n'
                '#ifndef REAL_MODEL_DATA_H\n#define REAL_MODEL_DATA_H\n')
        emit_array(f,'int8_t','model_conv_weights',weights)
        f.write('static const int32_t model_conv_biases[6][128] = {\n')
        for l in range(6):
            f.write(' {'+','.join(str(x) for x in biases[l*128:l*128+128])+'},\n')
        f.write('};\n')
        emit_array(f,'int8_t','model_dense1_weights',dense_w[0])
        emit_array(f,'int8_t','model_dense2_weights',dense_w[1])
        emit_array(f,'int32_t','model_dense1_bias',dense_b[0])
        emit_array(f,'int32_t','model_dense2_bias',dense_b[1])
        emit_array(f,'int8_t','model_image',imgq)
        f.write('static const float model_conv_gain[6] = {'+','.join(f'{x:.12g}' for x in gains)+'};\n')
        f.write('static const int model_conv_next_zi[6] = {'+','.join(map(str,next_zis))+'};\n')
        f.write('static const float model_dense_gain[2] = {'+','.join(f'{x:.12g}' for x in dense_gains)+'};\n')
        f.write('static const int model_dense_next_zi[2] = {'+','.join(map(str,dense_zis))+'};\n')
        f.write('#endif\n')
    print(f'Wrote {a.out}: {a.out.stat().st_size:,} bytes; real model weights + input converted')

if __name__=='__main__':main()
