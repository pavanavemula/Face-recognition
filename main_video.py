import cv2
from simple_facerec import SimpleFacerec
import matplotlib.pyplot as plt  # Importing matplotlib.pyplot

# Encode faces from a folder
sfr = SimpleFacerec()
sfr.load_encoding_images("images/")

# Load Camera
cap = cv2.VideoCapture(0)  # Try changing the index to 0 or 1 if 2 doesn't work

# Counters for accuracy calculation
total_faces = 0
correct_faces = 0

# Lists to store accuracy over time
accuracy_list = []
frame_count = 0

while True:
    ret, frame = cap.read()

    if not ret or frame is None or frame.size == 0:
        print("Failed to capture image from camera. Check camera connection and index.")
        break

    # Detect Faces
    face_locations, face_names = sfr.detect_known_faces(frame)

    for face_loc, name in zip(face_locations, face_names):
        y1, x1, y2, x2 = face_loc[0], face_loc[1], face_loc[2], face_loc[3]

        # Draw rectangle and name
        cv2.putText(frame, name, (x1, y1 - 10), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 0), 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 200), 4)

        # Update counters
        total_faces += 1
        if name != "Unknown":
            correct_faces += 1

    # Calculate accuracy and store it in the list
    if total_faces > 0:
        accuracy = (correct_faces / total_faces) * 100
        accuracy_list.append(accuracy)
        frame_count += 1

    cv2.imshow("Frame", frame)

    key = cv2.waitKey(1)
    if key == 27:  # Press 'Esc' to exit
        break

cap.release()
cv2.destroyAllWindows()

# Calculate and print accuracy once the loop ends
if total_faces > 0:
    accuracy = (correct_faces / total_faces) * 100
    print(f'Accuracy: {accuracy:.2f}%')
else:
    print("No faces were detected.")

# Plot the accuracy over time
plt.plot(range(frame_count), accuracy_list, marker='o')
plt.title('Accuracy over Time')
plt.xlabel('Frame Count')
plt.ylabel('Accuracy (%)')
plt.show()
