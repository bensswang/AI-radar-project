// === 設定區 ======================================
const int LED_PIN = 13;  // <<< LED 腳位：內建 LED 用 13，若外接就改成你的腳位
const int BLINK_DELAY = 300;  // 每次亮/滅的時間 (毫秒)
// ===============================================

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  Serial.begin(9600);  // <<< 要跟 Python 那邊 ARDUINO_BAUD 一樣 (現在是 9600)
  while (!Serial) {
    ; // 有些板子 (像 Leonardo) 需要等 Serial 準備好
  }
}

void loop() {
  // 有資料進來就讀
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n'); // 讀到換行 (\n) 結束

    cmd.trim();  // 去除前後空白/換行，避免 "GO\r" 之類的情況

    if (cmd == "GO") {
      blinkThreeTimes();
    }
  }
}

// 讓 LED 閃爍三次
void blinkThreeTimes() {
  for (int i = 0; i < 3; i++) {
    digitalWrite(LED_PIN, HIGH);  // 亮
    delay(BLINK_DELAY);
    digitalWrite(LED_PIN, LOW);   // 滅
    delay(BLINK_DELAY);
  }
}