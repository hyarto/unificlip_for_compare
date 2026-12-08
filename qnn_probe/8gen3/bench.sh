D=/data/local/tmp/unifyclip; Q=/data/local/tmp/yolo26/q252
export ADSP_LIBRARY_PATH="$Q/skel;/usr/lib/rfsa/adsp" LD_LIBRARY_PATH=$Q/lib
cd $D/t
for i in $(seq 20); do echo "pixel_values:=img_cat.f32"; done > vl20.txt
for i in $(seq 50); do echo "input_ids:=ids_cat.raw attention_mask:=mask_cat.raw"; done > tl50.txt
qnn-net-run --retrieve_context $D/SmartDetect_encoder.bin --backend $Q/lib/libQnnHtp.so --input_list vl20.txt --use_native_input_files --output_dir ob_v --log_level info > bv.log 2>&1
qnn-net-run --retrieve_context $D/TextEncoder.bin --backend $Q/lib/libQnnHtp.so --input_list tl50.txt --use_native_input_files --output_dir ob_t --log_level info > bt.log 2>&1
for f in bv bt; do echo "== $f"; python3 - $f.log <<'PY'
import re,sys
t=open(sys.argv[1]).read()
s=[float(x) for x in re.findall(r'([\d.]+)ms \[  INFO \]  <I> QnnGraph_execute started',t)]
d=[float(x) for x in re.findall(r'([\d.]+)ms \[  INFO \]  <I> QnnGraph_execute done',t)]
x=[b-a for a,b in zip(s,d)]
print('n=%d first=%.1fms  mean(excl first)=%.1fms min=%.1f max=%.1f'%(len(x),x[0],sum(x[1:])/len(x[1:]),min(x[1:]),max(x[1:])))
PY
done
