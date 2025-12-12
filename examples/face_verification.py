from pathlib import Path

import face_recognition

CURRENT_DIR = Path(__file__).parent.absolute()

if __name__ == '__main__':
    default = face_recognition.load_image_file(f"{CURRENT_DIR}/images/obama-default.png")
    obama = face_recognition.load_image_file(f"{CURRENT_DIR}/images/obama.png")
    biden = face_recognition.load_image_file(f"{CURRENT_DIR}/images/biden.png")

    default_encoding = face_recognition.face_encodings(default)[0]
    obama_encoding = face_recognition.face_encodings(obama)[0]
    biden_encoding = face_recognition.face_encodings(biden)[0]

    results = face_recognition.compare_faces([obama_encoding, biden_encoding], default_encoding)

    print(results)