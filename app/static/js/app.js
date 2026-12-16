(function () {
  "use strict";

  function initSidebarToggle() {
    var toggle = document.getElementById("sidebar-toggle");
    var backdrop = document.getElementById("sidebar-backdrop");
    if (!toggle) return;

    function closeSidebar() {
      document.body.classList.remove("sidebar-open");
    }

    toggle.addEventListener("click", function () {
      document.body.classList.toggle("sidebar-open");
    });

    if (backdrop) {
      backdrop.addEventListener("click", closeSidebar);
    }
  }

  function initDashboardFilters() {
    var grid = document.getElementById("active-cases-grid");
    var searchInput = document.getElementById("case-search");
    var statusSelect = document.getElementById("case-status-filter");
    var genderSelect = document.getElementById("case-gender-filter");
    var countEl = document.getElementById("filter-result-count");
    var emptyEl = document.getElementById("filter-empty-state");
    if (!grid || !searchInput) return;

    var cards = Array.prototype.slice.call(grid.querySelectorAll(".case-card"));

    function applyFilters() {
      var q = (searchInput.value || "").trim().toLowerCase();
      var status = statusSelect ? statusSelect.value : "";
      var gender = genderSelect ? genderSelect.value : "";
      var visible = 0;

      cards.forEach(function (card) {
        var haystack = (card.getAttribute("data-search") || "").toLowerCase();
        var cardStatus = card.getAttribute("data-status") || "";
        var cardGender = card.getAttribute("data-gender") || "";

        var matchQuery = !q || haystack.indexOf(q) !== -1;
        var matchStatus = !status || cardStatus === status;
        var matchGender = !gender || cardGender === gender;

        var show = matchQuery && matchStatus && matchGender;
        card.style.display = show ? "" : "none";
        if (show) visible += 1;
      });

      if (countEl) {
        countEl.textContent = "Showing " + visible + " of " + cards.length + " active case" + (cards.length === 1 ? "" : "s");
      }
      if (emptyEl) {
        emptyEl.style.display = cards.length > 0 && visible === 0 ? "block" : "none";
      }
    }

    searchInput.addEventListener("input", applyFilters);
    if (statusSelect) statusSelect.addEventListener("change", applyFilters);
    if (genderSelect) genderSelect.addEventListener("change", applyFilters);
    applyFilters();
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  function initUploadDropzones() {
    var zones = document.querySelectorAll("[data-upload-dropzone]");
    var IMAGE_EXT = new Set(["jpg", "jpeg", "png"]);
    var VIDEO_EXT = new Set(["mp4", "avi", "mov", "mkv"]);
    var MAX_IMAGE = 15 * 1024 * 1024;
    var MAX_VIDEO = 100 * 1024 * 1024;

    zones.forEach(function (zone) {
      var input = zone.querySelector('input[type="file"]');
      var previewId = zone.getAttribute("data-preview-target");
      var errorId = zone.getAttribute("data-error-target");
      var allowVideo = zone.getAttribute("data-allow-video") === "true";
      var preview = previewId ? document.getElementById(previewId) : null;
      var errorBox = errorId ? document.getElementById(errorId) : null;
      if (!input) return;

      function validateAndRender(files) {
        if (preview) preview.innerHTML = "";
        if (errorBox) errorBox.textContent = "";
        if (!files || !files.length) return true;

        var errors = [];
        Array.prototype.slice.call(files).forEach(function (file) {
          var parts = file.name.split(".");
          var ext = parts.length > 1 ? parts.pop().toLowerCase() : "";
          var isImg = IMAGE_EXT.has(ext);
          var isVid = allowVideo && VIDEO_EXT.has(ext);

          if (!isImg && !isVid) {
            errors.push(file.name + ": unsupported file type.");
            return;
          }
          if (file.size <= 0) {
            errors.push(file.name + ": file is empty.");
            return;
          }
          var limit = isImg ? MAX_IMAGE : MAX_VIDEO;
          if (file.size > limit) {
            errors.push(file.name + ": exceeds " + (limit / (1024 * 1024)) + " MB limit.");
            return;
          }

          if (!preview) return;
          var card = document.createElement("div");
          card.className = "preview-item";
          var url = URL.createObjectURL(file);

          if (isImg) {
            var img = document.createElement("img");
            img.src = url;
            img.alt = file.name;
            card.appendChild(img);
          } else {
            var vid = document.createElement("video");
            vid.src = url;
            vid.controls = true;
            card.appendChild(vid);
          }

          var meta = document.createElement("div");
          meta.className = "preview-meta";
          meta.textContent = file.name + " (" + formatBytes(file.size) + ")";
          card.appendChild(meta);
          preview.appendChild(card);
        });

        if (errors.length) {
          if (errorBox) errorBox.textContent = errors.join(" ");
          input.value = "";
          if (preview) preview.innerHTML = "";
          return false;
        }
        return true;
      }

      input.addEventListener("change", function () {
        validateAndRender(input.files);
      });

      input.addEventListener("invalid", function () {
        if (errorBox) {
          errorBox.textContent = "Please select at least one valid photo or video file.";
        }
        zone.scrollIntoView({ behavior: "smooth", block: "center" });
      });

      ["dragenter", "dragover"].forEach(function (evtName) {
        zone.addEventListener(evtName, function (e) {
          e.preventDefault();
          e.stopPropagation();
          zone.classList.add("is-dragover");
        });
      });

      ["dragleave", "drop"].forEach(function (evtName) {
        zone.addEventListener(evtName, function (e) {
          e.preventDefault();
          e.stopPropagation();
          zone.classList.remove("is-dragover");
        });
      });

      zone.addEventListener("drop", function (e) {
        var dropped = e.dataTransfer && e.dataTransfer.files;
        if (!dropped || !dropped.length) return;
        try {
          var dt = new DataTransfer();
          Array.prototype.slice.call(dropped).forEach(function (f) {
            dt.items.add(f);
          });
          input.files = dt.files;
        } catch (_err) {
          if (errorBox) {
            errorBox.textContent = "Your browser blocked drag-and-drop file attachment. Please click to select files.";
          }
          return;
        }
        validateAndRender(input.files && input.files.length ? input.files : dropped);
      });
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initSidebarToggle();
    initDashboardFilters();
    initUploadDropzones();
  });
})();
