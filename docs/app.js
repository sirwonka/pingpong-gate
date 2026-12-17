document.addEventListener("DOMContentLoaded", () => {
  const ball = document.getElementById("ball");
  const roleEl = document.getElementById("role");
  const lineEl = document.getElementById("line");
  const countEl = document.getElementById("count");
  const nextBtn = document.getElementById("next");

  const turns = [
    [44, 156, "INTERROGATOR", lineEl ? lineEl.textContent : ""],
    [134, 46, "ARCHITECT", "Generate a unique request key and store the charge result so a retry can reuse it."],
    [239, 160, "INTERROGATOR", "Two workers see an empty cache at the same time. Both submit a charge before either stores a result."],
    [329, 45, "ARCHITECT", "Reserve the key with a unique database constraint. Send the same key to a provider that supports idempotency."],
    [416, 152, "REVIEWER / HOLD", "Test two concurrent retries and a crash after provider acceptance. Verify one charge and one recoverable result."],
  ];

  let idx = 0;
  if (nextBtn && ball && roleEl && lineEl && countEl) {
    nextBtn.addEventListener("click", () => {
      idx = (idx + 1) % turns.length;
      const [x, y, role, text] = turns[idx];
      ball.setAttribute("cx", String(x));
      ball.setAttribute("cy", String(y));
      roleEl.textContent = role;
      lineEl.textContent = text;
      countEl.textContent = `0${idx + 1} / 05`;
      nextBtn.textContent = idx === 4 ? "Replay \u21ba" : "Next turn \u2192";
    });
  }

  const copyBtn = document.getElementById("copy-btn");
  const installCmd = document.getElementById("install-cmd");
  if (copyBtn && installCmd) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(installCmd.textContent || "");
        copyBtn.textContent = "Copied!";
        setTimeout(() => {
          copyBtn.textContent = "Copy";
        }, 1800);
      } catch {
        copyBtn.textContent = "Select";
      }
    });
  }
});
