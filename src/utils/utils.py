import os
import datetime
import json
import cv2
import yaml
import numpy as np
import requests
from requests.auth import HTTPDigestAuth, HTTPBasicAuth
from src.utils.logger import Log

log = Log()
log_process = log.get_logger(app="UTILS")
#All utils used in this service

#DOCS UTILS
def load_json(json_path):
    with open(json_path, 'r') as f:
        json_data = json.load(f)
    return json_data

def dump_json(json_path:str,data,indent:int=4):
    status = False
    try:
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=4)
        status = True
        log_process.success(f"File {json_path} updated")
    except Exception as e:
        log_process.error(f"File {json_path} not uppdated: {e}")
        pass
    return status

def makedir(path):
    if not os.path.exists(path): 
        os.makedirs(path,exist_ok=True)

def stringify_dict(data,key=None):
    if key != None:
        dict_string = json.dumps(data.get(key,{})).replace("{","{{").replace("}","}}")
    else:
        dict_string = json.dumps(data).replace("{","{{").replace("}","}}")
    return dict_string

#YAML UTILS
def load_yaml(yaml_path):
    """
    Load a YAML file from the given path.
    Args:
        yaml_path (str): Path to the YAML file.
    Returns:
        dict: Parsed YAML data.
    """
    with open(yaml_path, 'r') as f:
        yaml_data = yaml.safe_load(f)
    return yaml_data

def dump_yaml(yaml_path:str,data):
    """
    Dump data to a YAML file at the specified path.
    Args:
        yaml_path (str): Path to the YAML file.
        data (dict): Data to be written to the YAML file.
    """
    with open(yaml_path, 'w') as f:
            yaml.safe_dump(data, f)


#CAM UTILS

def video_capture(source=0,title=None,quit_key='q'):
    """
    Create and return a cv2 VideoCapture object
    :param source: Camera index or RTSP URL
    :return: cv2.VideoCapture object or None if failed
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        log_process.error(f"Cannot open video source: {source}")
        exit()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            log_process.warning("Failed to grab frame")
            break
        # Process the frame (e.g., display it)
        if title  == None:
            title = f"Video Source: {source}"
        cv2.imshow(f"{title}", frame)
        if cv2.waitKey(1) & 0xFF == ord(f'{quit_key}'):
            break
    cap.release()
    log_process.info("Released video resource and closed all windows")
    cv2.destroyAllWindows()
    
def auth_video_capture(url, username, password, title=None, quit_key='q'):
    """
    Capture video from a source requiring HTTP Digest Authentication.
    Works with MJPEG multipart streams.
    """
    with requests.get(url, auth=HTTPDigestAuth(username, password), stream=True) as resp:
        if resp.status_code != 200:
            log_process.error(f"Failed to connect to {url}, status={resp.status_code}")
            return

        bytes_buffer = b""
        for chunk in resp.iter_content(chunk_size=1024):
            bytes_buffer += chunk
            a = bytes_buffer.find(b"\xff\xd8")  # JPEG start
            b = bytes_buffer.find(b"\xff\xd9")  # JPEG end

            if a != -1 and b != -1:
                jpg = bytes_buffer[a:b+2]
                bytes_buffer = bytes_buffer[b+2:]

                frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)

                if frame is None:
                    log_process.warning("Could not decode frame")
                    continue

                if title is None:
                    title = f"Virtual Camera (Digest Auth): {url}"
                cv2.imshow(title, frame)

                if cv2.waitKey(1) & 0xFF == ord(f"{quit_key}"):
                    break

    cv2.destroyAllWindows()
    log_process.info("Released video resource and closed all windows")
    

# HTTP

def get_auth(setting:dict):
    if setting['auth'] == 'digest':
        auth = HTTPDigestAuth(setting['username'], setting['password'])
    elif setting['auth'] == 'basic':
        auth = HTTPBasicAuth(setting['username'], setting['password'])
    else:
        auth = None
    return auth


def get_parent_process(kwargs):
    parent_process = None
    if 'parent_process' in kwargs:
        parent_process = kwargs['parent_process']
    return parent_process


#Name UTILS

def get_filename(path):
    file_name = os.path.basename(path)
    file = os.path.splitext(file_name)[0]
    return file

#time
def format_time_obj(t_str):
    """Return datetime.time truncated to milliseconds precision (no rounding) from string.""" 
    t = datetime.datetime.strptime(t_str, "%H:%M:%S.%f").time()
    return t.replace(microsecond=(t.microsecond // 1000) * 1000)

def format_time_str(t_str_or_obj=datetime.datetime.now(),digit=3):
    """
    Format a time (string or datetime.time) into HH:MM:SS.fff with exactly 3 digits after decimal.
    Examples:
    '10:58:00.287541' -> '10:58:00.287'
    '10:58:00.2' -> '10:58:00.200'
    '10:58:00' -> '10:58:00.000'
    """
    if isinstance(t_str_or_obj, str):
        t = datetime.datetime.strptime(t_str_or_obj, "%H:%M:%S.%f").time()
    else:
        t = t_str_or_obj

    # Truncate to milliseconds
    ms = (t.microsecond // 1000)
    # Return formatted string with exactly 3 digits after the decimal
    return f"{t.strftime('%H:%M:%S')}.{ms:0{digit}d}"