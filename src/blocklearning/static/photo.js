// BlockLearning 사진: 폰 카메라로 찍은·고른 사진을 긴 변 1024px JPEG로 줄임 (사진 방향(EXIF)을 바로잡은 뒤).
// 데이터 준비의 [● 찍기]·[+ 사진 더하기]와 ⑤ [사진 찍고 추론]이 함께 씀. 사진은 브라우저 안에서만 다룸 (밖으로 보내지 않음).
(function () {
"use strict";
const MAX = 1024, QUALITY = 0.9;

function fitSize(w, h, max = MAX) {                     // 긴 변이 max를 넘으면 줄인 크기 (늘리지는 않음)
  const k = Math.min(1, max / Math.max(1, w, h));
  return [Math.max(1, Math.round(w * k)), Math.max(1, Math.round(h * k))];
}
const API = { fitSize };
if (typeof module !== "undefined") module.exports = API;
if (typeof document === "undefined") return;           // node: 화면 없음

async function decode(file) {                           // 파일 → 그릴 수 있는 그림 (방향 바로잡음). createImageBitmap이 못 읽으면 <img>로 (브라우저가 방향을 맞춤)
  try { return await createImageBitmap(file, { imageOrientation: "from-image" }); } catch (e) { /* 아래로 */ }
  const url = URL.createObjectURL(file);
  try {
    const im = new Image();
    im.src = url;
    await im.decode();
    return im;
  } catch (e) {
    throw { message: `그림으로 읽을 수 없음: ${file.name || "사진"}`, hint: "jpg·png 사진을 고르세요" };
  } finally { setTimeout(() => URL.revokeObjectURL(url), 1000); }
}
// 파일(Blob) 또는 지금 비디오 화면 → JPEG Blob (긴 변 1024px)
async function shrink(src) {
  const video = typeof HTMLVideoElement !== "undefined" && src instanceof HTMLVideoElement;
  const img = video ? src : await decode(src);
  const w = video ? img.videoWidth : img.naturalWidth || img.width, h = video ? img.videoHeight : img.naturalHeight || img.height;
  if (!w || !h) throw { message: "사진을 만들 수 없음", hint: "다시 찍어 보세요" };
  const [cw, ch] = fitSize(w, h), c = document.createElement("canvas");
  c.width = cw; c.height = ch;
  c.getContext("2d").drawImage(img, 0, 0, cw, ch);
  if (img.close) img.close();
  return new Promise((ok, no) => c.toBlob((b) => (b ? ok(b) : no({ message: "사진을 만들 수 없음", hint: "다시 찍어 보세요" })), "image/jpeg", QUALITY));
}
function b64(blob) {                                     // Blob → base64 (data: 앞부분 뺀 것)
  return new Promise((ok, no) => {
    const r = new FileReader();
    r.onload = () => ok(String(r.result).slice(String(r.result).indexOf(",") + 1));
    r.onerror = () => no(r.error);
    r.readAsDataURL(blob);
  });
}
function pickPhotos(opts = {}) {                         // 사진 고르기: opts.camera면 카메라로 한 장 (capture), 아니면 사진첩에서 여러 장
  return new Promise((resolve) => {
    const inp = document.createElement("input");
    inp.type = "file";
    inp.accept = "image/*";
    if (opts.camera) inp.setAttribute("capture", "environment");
    else inp.multiple = true;
    inp.onchange = () => resolve(Array.from(inp.files || []));
    inp.click();
  });
}
window.DLPhoto = Object.assign({ shrink, b64, pickPhotos }, API);
})();
