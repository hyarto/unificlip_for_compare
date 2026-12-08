D=/data/local/tmp/unifyclip
Q=/data/local/tmp/yolo26/q252
export ADSP_LIBRARY_PATH="$Q/skel;/usr/lib/rfsa/adsp"
export LD_LIBRARY_PATH=$Q/lib
cd $D/t
time qnn-net-run --retrieve_context $D/TextEncoder.bin --backend $Q/lib/libQnnHtp.so --input_list text_list.txt --use_native_input_files --output_dir out_text --log_level info 2>&1 > run_text.log; head -60 run_text.log | cut -c1-220
