"""Keep the Streamlit Community Cloud app awake.

Community Cloud puts apps to sleep after 12 hours without visitors, and a plain HTTP request
does not count as a visit. This script opens the app in a real (headless) browser, clicks the
"Yes, get this app back up!" button if the app is asleep, and checks that the app loads.
It is run every 6 hours by .github/workflows/keep-alive.yml.

Run locally with:  python scripts/keep_alive.py
"""
import os
import re
import sys

from playwright.sync_api import sync_playwright

APP_URL = os.environ.get('APP_URL', 'https://heart-disease-prediction-anshu8895.streamlit.app/')
APP_TITLE = 'Heart Disease Risk Prediction'   # text that is visible once the app has loaded
WAKE_BUTTON = re.compile('get this app back up', re.IGNORECASE)
TIMEOUT_SECONDS = 180


def app_title_visible(page):
    # The app runs inside an iframe on *.streamlit.app, so look in every frame
    return any(frame.get_by_text(APP_TITLE).count() > 0 for frame in page.frames)


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            page.goto(APP_URL, timeout=60_000)
        except Exception as error:
            print(f"Could not open {APP_URL}: {error}")
            browser.close()
            return 1

        page.wait_for_timeout(10_000)   # give the page time to show either the app or the sleep screen

        wake_button = page.get_by_role('button', name=WAKE_BUTTON)
        if wake_button.count() > 0:
            print("App was asleep, waking it up")
            wake_button.first.click()

        # Wait until the app's title appears, checking every 5 seconds
        for _ in range(TIMEOUT_SECONDS // 5):
            if app_title_visible(page):
                print(f"App is awake: {APP_URL}")
                browser.close()
                return 0
            page.wait_for_timeout(5_000)

        print(f"App did not load within {TIMEOUT_SECONDS} seconds: {APP_URL}")
        page.screenshot(path='keep_alive_failure.png')
        browser.close()
        return 1


if __name__ == '__main__':
    sys.exit(main())
