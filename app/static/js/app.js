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

  function initCasePhotoManager() {
    var managers = document.querySelectorAll("[data-case-photo-manager]");
    var MAX_BYTES = 10 * 1024 * 1024;
    var ALLOWED_EXT = new Set(["jpg", "jpeg", "png"]);

    managers.forEach(function (root) {
      var form = root.closest("form");
      var realInput = root.querySelector("[data-photo-real-input]");
      var pickerInput = root.querySelector("[data-photo-picker-input]");
      var addBtn = root.querySelector("[data-photo-add-btn]");
      var dropzone = root.querySelector("[data-photo-dropzone]");
      var previewGrid = root.querySelector("[data-photo-new-grid]");
      var existingGrid = root.querySelector("[data-photo-existing-grid]");
      var countEl = root.querySelector("[data-photo-count]");
      var errorEl = root.querySelector("[data-photo-error]");
      var maxPhotos = parseInt(root.getAttribute("data-max-photos") || "6", 10);
      var removedContainer = root.querySelector("[data-photo-removed-inputs]");

      if (!realInput || !pickerInput) return;

      var newFiles = [];

      function getKeptExistingCount() {
        if (!existingGrid) return 0;
        return existingGrid.querySelectorAll(".photo-thumb-card:not(.is-removing)").length;
      }

      function syncInput() {
        try {
          var dt = new DataTransfer();
          newFiles.forEach(function (f) {
            dt.items.add(f);
          });
          realInput.files = dt.files;
        } catch (_err) {
          // Fallback in restricted environments
        }
      }

      function updateStatus() {
        var keptExisting = getKeptExistingCount();
        var total = keptExisting + newFiles.length;
        if (countEl) {
          if (newFiles.length === 0 && !existingGrid) {
            countEl.textContent = "0 photo(s) selected — please add at least one JPG/PNG photo.";
          } else if (existingGrid) {
            countEl.textContent = newFiles.length + " new photo(s) selected · " + total + " total photo(s) after save (max " + maxPhotos + ")";
          } else {
            countEl.textContent = newFiles.length + " photo(s) selected (max " + maxPhotos + ")";
          }
        }
      }

      function renderNewGrid() {
        if (!previewGrid) return;
        previewGrid.innerHTML = "";
        var hasExistingKept = getKeptExistingCount() > 0;

        newFiles.forEach(function (file, idx) {
          var card = document.createElement("div");
          card.className = "photo-thumb-card";

          var removeBtn = document.createElement("button");
          removeBtn.type = "button";
          removeBtn.className = "thumb-remove-btn";
          removeBtn.setAttribute("aria-label", "Remove photo");
          removeBtn.textContent = "×";
          removeBtn.addEventListener("click", function () {
            newFiles.splice(idx, 1);
            syncInput();
            renderNewGrid();
            updateStatus();
            if (errorEl) errorEl.textContent = "";
          });
          card.appendChild(removeBtn);

          var img = document.createElement("img");
          img.src = URL.createObjectURL(file);
          img.alt = file.name;
          card.appendChild(img);

          var caption = document.createElement("div");
          caption.className = "thumb-caption";
          caption.title = file.name;
          caption.textContent = file.name;
          card.appendChild(caption);

          var actions = document.createElement("div");
          actions.className = "thumb-actions";
          if (!hasExistingKept && idx === 0) {
            var mainTag = document.createElement("span");
            mainTag.className = "badge badge-approved";
            mainTag.textContent = "Main photo";
            actions.appendChild(mainTag);
          } else if (idx > 0 || !hasExistingKept) {
            var makeMain = document.createElement("button");
            makeMain.type = "button";
            makeMain.className = "thumb-link-btn";
            makeMain.textContent = "Make main";
            makeMain.addEventListener("click", function () {
              var picked = newFiles.splice(idx, 1)[0];
              newFiles.unshift(picked);
              syncInput();
              renderNewGrid();
            });
            actions.appendChild(makeMain);
          }
          card.appendChild(actions);

          previewGrid.appendChild(card);
        });
      }

      function addFiles(fileList) {
        if (errorEl) errorEl.textContent = "";
        if (!fileList || !fileList.length) return;

        var errors = [];
        Array.prototype.slice.call(fileList).forEach(function (file) {
          var parts = file.name.split(".");
          var ext = parts.length > 1 ? parts.pop().toLowerCase() : "";
          var isImageMime = file.type && file.type.indexOf("image/") === 0;
          if (!ALLOWED_EXT.has(ext) || (file.type && !isImageMime)) {
            errors.push(file.name + ": only JPG/PNG images are allowed.");
            return;
          }
          if (file.size <= 0) {
            errors.push(file.name + ": file is empty.");
            return;
          }
          if (file.size >= MAX_BYTES) {
            errors.push(file.name + ": must be under 10 MB.");
            return;
          }
          if (getKeptExistingCount() + newFiles.length >= maxPhotos) {
            errors.push("Maximum " + maxPhotos + " photos allowed per case.");
            return;
          }
          newFiles.push(file);
        });

        if (errors.length && errorEl) {
          errorEl.textContent = errors.join(" ");
        }
        syncInput();
        renderNewGrid();
        updateStatus();
      }

      if (addBtn) {
        addBtn.addEventListener("click", function () {
          pickerInput.click();
        });
      }

      pickerInput.addEventListener("change", function () {
        addFiles(pickerInput.files);
        pickerInput.value = "";
      });

      if (dropzone) {
        dropzone.addEventListener("click", function (e) {
          if (e.target.closest("button")) return;
          pickerInput.click();
        });
        ["dragenter", "dragover"].forEach(function (evtName) {
          dropzone.addEventListener(evtName, function (e) {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add("is-dragover");
          });
        });
        ["dragleave", "drop"].forEach(function (evtName) {
          dropzone.addEventListener(evtName, function (e) {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove("is-dragover");
          });
        });
        dropzone.addEventListener("drop", function (e) {
          var dropped = e.dataTransfer && e.dataTransfer.files;
          addFiles(dropped);
        });
      }

      if (existingGrid) {
        existingGrid.querySelectorAll(".photo-thumb-card").forEach(function (card) {
          var photoId = card.getAttribute("data-photo-id");
          var removeBtn = card.querySelector("[data-existing-remove]");
          var undoBtn = card.querySelector("[data-existing-undo]");
          var statusBadge = card.querySelector("[data-existing-removing-tag]");

          function setRemoving(removing) {
            card.classList.toggle("is-removing", removing);
            if (removeBtn) removeBtn.style.display = removing ? "none" : "inline-flex";
            if (undoBtn) undoBtn.style.display = removing ? "inline" : "none";
            if (statusBadge) statusBadge.style.display = removing ? "inline-flex" : "none";

            if (removedContainer) {
              var existingHidden = removedContainer.querySelector('input[value="' + photoId + '"]');
              if (removing && !existingHidden) {
                var hidden = document.createElement("input");
                hidden.type = "hidden";
                hidden.name = "remove_photo";
                hidden.value = photoId;
                removedContainer.appendChild(hidden);
              } else if (!removing && existingHidden) {
                existingHidden.remove();
              }
            }
            renderNewGrid();
            updateStatus();
            if (errorEl) errorEl.textContent = "";
          }

          if (removeBtn) {
            removeBtn.addEventListener("click", function () {
              setRemoving(true);
            });
          }
          if (undoBtn) {
            undoBtn.addEventListener("click", function () {
              if (getKeptExistingCount() + newFiles.length >= maxPhotos) {
                if (errorEl) errorEl.textContent = "Maximum " + maxPhotos + " photos allowed. Remove another photo before undoing.";
                return;
              }
              setRemoving(false);
            });
          }
        });
      }

      if (form) {
        form.addEventListener("submit", function (e) {
          var total = getKeptExistingCount() + newFiles.length;
          if (total <= 0) {
            e.preventDefault();
            if (errorEl) errorEl.textContent = "Please keep or upload at least one photograph before submitting.";
            root.scrollIntoView({ behavior: "smooth", block: "center" });
          } else if (total > maxPhotos) {
            e.preventDefault();
            if (errorEl) errorEl.textContent = "Maximum " + maxPhotos + " photos allowed per case.";
            root.scrollIntoView({ behavior: "smooth", block: "center" });
          }
        });
      }

      updateStatus();
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initSidebarToggle();
    initDashboardFilters();
    initUploadDropzones();
    initCasePhotoManager();
  });
})();
