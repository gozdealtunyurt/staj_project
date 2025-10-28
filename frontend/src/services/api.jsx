export async function sendImage(file) {
    const formData = new FormData();
    formData.append("file", file);
  
    const res = await fetch("http://localhost:5000/predict", {
      method: "POST",
      body: formData,
    });
  
    return res.json();
  }
  