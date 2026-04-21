def extract_frame(input_path,output_path,frame_skip=50):
  import os,subprocess,pathlib
  out=os.path.join(output_path,f"{pathlib.Path(input_path).stem}_%04d.jpg")
  cmd=["ffmpeg", "-i", input_path,
        "-vf", f"select='not(mod(n\\,{frame_skip}))'",
        "-vsync", "vfr",
        out]
  subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)