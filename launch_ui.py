
import sys

from PySide6.QtWidgets import QApplication

from ui.workstation_window import MainWindow

def main() -> int:
    """
    Initialise and launch the Registration Workstation.
    """

    # Create the Qt application
    app = QApplication(sys.argv)

    # Create the main workstation window
    window = WorkstationWindow()

    # Display the window
    window.show()

    # Start the Qt event loop
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
