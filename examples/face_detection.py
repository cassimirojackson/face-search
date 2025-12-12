from pathlib import Path

import face_recognition

CURRENT_DIR = Path(__file__).parent.absolute()


if __name__ == '__main__':
    image = face_recognition.load_image_file(f'{CURRENT_DIR}/images/obama-family.png')
    face_locations = face_recognition.face_locations(image)
    print(face_locations)
