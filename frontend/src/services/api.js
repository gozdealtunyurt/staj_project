export async function sendImage(file) {
    const formData = new FormData();
    formData.append("file", file);
  
    const res = await fetch("http://127.0.0.1:5000/predict", {
      method: "POST",
      body: formData,
    });
  
    if (!res.ok) {
      throw new Error("Sunucu hatası!");
    }
  
    return await res.json(); // {mask: "...", overlay: "..."}
  }
  