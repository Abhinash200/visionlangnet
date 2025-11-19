const fileInput = document.getElementById("fileInput")
const previewImage = document.getElementById("previewImage")
const generateBtn = document.getElementById("generateBtn")
const downloadBtn = document.getElementById("downloadBtn")
const top3Toggle = document.getElementById("top3Toggle")
const captionText = document.getElementById("captionText")
const confidenceFill = document.getElementById("confidenceFill")
const confidenceValue = document.getElementById("confidenceValue")
const top3Container = document.getElementById("top3Container")
const top3List = document.getElementById("top3List")
const loading = document.getElementById("loading")
const darkToggle = document.getElementById("darkToggle")
const sampleImages = document.querySelectorAll(".sample-img")

let currentCaption = ""

if (localStorage.getItem("theme") === "dark") {
    document.body.classList.add("dark-mode")
    darkToggle.textContent = "☀️ Light Mode"
}

darkToggle.addEventListener("click", () => {
    const isDark = document.body.classList.toggle("dark-mode")
    darkToggle.textContent = isDark ? "☀️ Light Mode" : "🌙 Dark Mode"
    localStorage.setItem("theme", isDark ? "dark" : "light")
})

fileInput.addEventListener("change", e => {
    const file = e.target.files[0]
    if (!file) return
    const url = URL.createObjectURL(file)
    previewImage.src = url
})

sampleImages.forEach(img => {
    img.addEventListener("click", () => {
        const src = img.dataset.src
        previewImage.src = src
        fetch(src).then(res => res.blob()).then(blob => {
            const file = new File([blob], "sample.jpg", { type: blob.type })
            const dt = new DataTransfer()
            dt.items.add(file)
            fileInput.files = dt.files
        })
    })
})

generateBtn.addEventListener("click", async () => {
    if (!fileInput.files[0]) {
        alert("Please upload or select an image.")
        return
    }
    loading.classList.remove("hidden")
    captionText.textContent = ""
    confidenceFill.style.width = "0%"
    confidenceValue.textContent = "0%"
    top3Container.classList.add("hidden")
    top3List.innerHTML = ""
    const formData = new FormData()
    formData.append("image", fileInput.files[0])
    try {
        const res = await fetch("http://localhost:7860/api/caption", {
            method: "POST",
            body: formData
        })
        const data = await res.json()
        currentCaption = data.caption || ""
        captionText.textContent = currentCaption || "No caption generated."
        const conf = Math.round((data.confidence || 0) * 100)
        confidenceFill.style.width = conf + "%"
        confidenceValue.textContent = conf + "%"
        if (top3Toggle.checked && Array.isArray(data.top3)) {
            top3Container.classList.remove("hidden")
            top3List.innerHTML = ""
            data.top3.forEach(c => {
                const li = document.createElement("li")
                li.textContent = c
                top3List.appendChild(li)
            })
        }
    } catch (e) {
        captionText.textContent = "Error calling backend."
    } finally {
        loading.classList.add("hidden")
    }
})

downloadBtn.addEventListener("click", () => {
    if (!currentCaption) {
        alert("No caption to download yet.")
        return
    }
    const blob = new Blob([currentCaption], { type: "text/plain" })
    const url = URL.createObjectURL(blob)
    const a = document.createElement("a")
    a.href = url
    a.download = "caption.txt"
    document.body.appendChild(a)
    a.click()
    a.remove()
    URL.revokeObjectURL(url)
})
