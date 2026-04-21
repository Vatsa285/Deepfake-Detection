import os 
import subprocess,pathlib
from multiprocessing import Pool
from extractor import extract_frame
from multiprocessing import freeze_support
def main():
  path="C:\\Users\\Admin\\.cache\\kagglehub\\datasets\\xdxd003\\ff-c23\\versions\\1\\FaceForensics++_C23"
  o_path="C:\\Users\\Admin\\Desktop\\MLG\\Dataset"
  test_dir=os.path.join(o_path,"test_frames")
  train_dir=os.path.join(o_path,'train_frames')
  args=[]
  os.makedirs(test_dir,exist_ok=True)     #creating directories to store the frames for testing and training
  os.makedirs(train_dir,exist_ok=True)
  for files in os.listdir(path):  #Iterate through every files in FaceForencis dataset
    vedio_count=0
    path_file=os.path.join(path,files)
    print("Extracting from ",files)
    for vedio in os.listdir(path_file):
      if vedio.endswith('.mp4'):
        path_input=os.path.join(path_file,vedio)
        if vedio_count<800:
          outd=train_dir
        else:
          outd=test_dir
        if files.lower()=="original":
          out_dir=os.path.join(outd,"real")
        else:
          out_dir=os.path.join(outd,"fake")
        args.append((path_input,out_dir))
        os.makedirs(out_dir,exist_ok=True)
        vedio_count+=1
  with Pool(processes=12) as pool:
    pool.starmap(extract_frame, args)

if __name__=="__main__":
  freeze_support()
  main()