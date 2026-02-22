let video = document.getElementById("video");
let currentGesture = document.getElementById("currentGesture");

let liveMode = false;

navigator.mediaDevices.getUserMedia({ video: true }).then(stream => {
    video.srcObject = stream;
});

video.addEventListener("loadeddata", () => {
    startSendingFrames();
});

function startSendingFrames() {
    let canvas = document.createElement("canvas");
    let ctx = canvas.getContext("2d");

    function loop() {
        if (video.videoWidth > 0) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            ctx.drawImage(video, 0, 0);

            let dataURL = canvas.toDataURL("image/jpeg");

            fetch("/api/frame_record", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ frame: dataURL })
            });

            if (liveMode) {
                fetch("/api/live", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ frame: dataURL })
                })
                .then(r => r.json())
                .then(d => {
                    if (d.gesture) {
                        currentGesture.innerText = d.gesture;
                    } else {
                        currentGesture.innerText = "None";
                    }
                });
            }
        }

        requestAnimationFrame(loop);
    }

    loop();
}

function startLive() {
    liveMode = true;
    fetch("/api/live_toggle", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({mode: true})
    });
}

function stopLive() {
    liveMode = false;
    currentGesture.innerText = "None";
    fetch("/api/live_toggle", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({mode: false})
    });
}

function refreshGestures() {
    fetch("/api/labels").then(r => r.json()).then(labels => {
        let ul = document.getElementById("gestureList");
        let select = document.getElementById("controlGesture");

        ul.innerHTML = "";
        select.innerHTML = "";

        Object.keys(labels).forEach(g => {
            ul.innerHTML += `<li>${g} <button onclick="deleteGesture('${g}')">Delete</button></li>`;
            select.innerHTML += `<option>${g}</option>`;
        });

        refreshControls();
    });
}

function addGesture() {
    let name = document.getElementById("newGesture").value;
    fetch("/api/add_label", {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify({name})
    }).then(() => refreshGestures());
}

function deleteGesture(g) {
    fetch("/api/delete_label", {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify({name: g})
    }).then(() => refreshGestures());
}

function refreshControls() {
    fetch("/api/controls").then(r => r.json()).then(ctrls => {
        let tbl = document.getElementById("controlTable");
        tbl.innerHTML = "<tr><th>Gesture</th><th>Type</th><th>Value</th></tr>";

        Object.keys(ctrls).forEach(g => {
            let c = ctrls[g];
            tbl.innerHTML += `<tr>
                <td>${g}</td>
                <td>${c.type}</td>
                <td>${c.value}</td>
            </tr>`;
        });
    });
}

function saveControl() {
    let gesture = document.getElementById("controlGesture").value;
    let type = document.getElementById("controlType").value;
    let value = document.getElementById("controlValue").value;

    fetch("/api/set_control", {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify({gesture, type, value})
    }).then(() => refreshControls());
}

function startRecord() {
    let g = prompt("Gesture name?");
    fetch("/api/start_record", {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify({gesture: g})
    });
}

function stopRecord() {
    fetch("/api/stop_record", {
        method: "POST"
    })
    .then(r => r.json())
    .then(d => alert("Saved samples: " + d.saved));
}

function trainModel() {
    fetch("/api/train", {method: "POST"})
        .then(() => alert("Model trained!"));
}

refreshGestures();