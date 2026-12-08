D=/data/local/tmp/unifyclip
Q=/data/local/tmp/yolo26/q252
export ADSP_LIBRARY_PATH="$Q/skel;/usr/lib/rfsa/adsp"
export LD_LIBRARY_PATH=$Q/lib
cd $D/t
free -m | head -2
time qnn-net-run --retrieve_context $D/SmartDetect_encoder.bin --backend $Q/lib/libQnnHtp.so --input_list vis_list.txt --use_native_input_files --output_dir out_vis --log_level info > run_vis.log 2>&1
echo rc=$?
grep -E "execute (started|done)|createFromBinary|WARNING|ERROR|rror" run_vis.log | cut -c1-200 | head -30
