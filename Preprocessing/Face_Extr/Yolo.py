import urllib.request

url = "https://github.com/YapaLab/yolo-face/releases/download/v0.0.0/yolov10l-face.pt"
save_path = "C:\\Users\\Admin\\Desktop\\MLG\\Preprocessing\\Face_Extr\\yolov10l-face.pt"

urllib.request.urlretrieve(url, save_path)

print("Downloaded:", save_path)
