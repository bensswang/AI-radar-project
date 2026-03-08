#include <Servo.h>

Servo myServo;
const int SERVO_PIN = 9;

int angle = 90;          // 初始角度 90 度
bool systemOn = false;   // 是否接受 LEFT/RIGHT

void setup() {
  Serial.begin(9600);
  while (!Serial) { ; }

  myServo.attach(SERVO_PIN);
  myServo.write(angle);

  Serial.println("System Ready.");
  Serial.println("Commands: TURNON / OFF / LEFT / RIGHT");
}

void loop() {
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();   // 去掉換行與空白

    // 看看實際收到什麼字串
    Serial.print("Got cmd: [");
    Serial.print(cmd);
    Serial.println("]");

    // ===== 電源控制 =====
    if (cmd == "TURNON") {
      systemOn = true;
      Serial.println("System ON");
      return; // 處理完這個指令就先結束 loop()
    }

    if (cmd == "OFF") {
      systemOn = false;
      Serial.println("System OFF");
      return;
    }

    // ===== OFF 狀態下，忽略其他指令 =====
    if (!systemOn) {
      Serial.println("Ignored: system is OFF");
      return;
    }

    // ===== 伺服控制 =====
    if (cmd == "LEFT") {
      angle += 15;
      if (angle > 180) angle = 180;
      myServo.write(angle);
      Serial.print("LEFT  -> Angle: ");
      Serial.println(angle);
    }
    else if (cmd == "RIGHT") {
      angle -= 15;
      if (angle < 0) angle = 0;
      myServo.write(angle);
      Serial.print("RIGHT -> Angle: ");
      Serial.println(angle);
    }
    else {
      Serial.println("Unknown command");
    }
  }
}