cd /DATA/dexgym/wristobs/tmp/video
ffmpeg -y -loglevel error -i new1_demo.mp4 -i new1_ref.mp4 -i new1_sim.mp4 -i new1_robot.mp4 -filter_complex "[0]scale=958:538:flags=lanczos,pad=960:540:0:0:white[a];[1]scale=958:538:flags=lanczos,pad=960:540:2:0:white[b];[2]scale=958:538:flags=lanczos,pad=960:540:0:2:white[c];[3]scale=958:538:flags=lanczos,pad=960:540:2:2:white[d];[a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]" -map "[v]" -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -movflags +faststart new1_four_panels.mp4
for t in 0 2 3.5 5.5 8.2 11 14; do ffmpeg -y -loglevel error -ss $t -i new1_four_panels.mp4 -frames:v 1 g_$t.png; done
/DATA/dexgym/venv/bin/python - <<"P"
import numpy as np; from PIL import Image
r=[]
for t in "0 2 3.5 5.5 8.2 11 14".split(): a=np.asarray(Image.open(f"g_{t}.png").convert("RGB")); r.append(np.hstack([a[:540,:960],a[:540,960:],a[540:,:960],a[540:,960:]]))
Image.fromarray(np.vstack(r)).resize((2560,2520),Image.LANCZOS).save("new1_contact_sheet.png")
P
for f in new1_*.mp4; do ls -la $f | cut -c20-; ffprobe -v error -select_streams v -show_entries stream=codec_name,pix_fmt,width,height,nb_frames,duration -of csv=p=0 $f; done
